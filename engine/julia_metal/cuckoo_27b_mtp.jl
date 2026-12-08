# cuckoo_27b_mtp.jl
# ==============================================================================
# Native Multi-Token Prediction (`MTP_v35_S255_FP16.sph`, `418 MiB` `i8`)
# Speculative Decoding Engine for `Cuckoo v2` (`Qwen3.8-27B`) in Pure Julia + Metal!
#
# Key Kernel Innovations (`r_min` + `CAT(0)` + `M103`):
#   1. `M103` Exact Dominator `KV-only` MTP Prefill (`_enc_mtp_prefill_kv_only!`):
#      on all `0 .. Tp - 2` prompt tokens, MTP computes ONLY `fc + in_ln + [wk, wv]`
#      (`62.5 MB` instead of `418 MB + SDPA` -> `6x` lighter prefill, `0.0` ULP exact!).
#   2. Direct-Indexed `k4v4_h256_s63` + `CAT(0)` 1-Pole on BOTH 16 Main layers AND MTP
#      layer -> fits full `256K` (`262,144` tokens) in `20 GiB` with `0` swap on 32 GiB Mac!
#   3. Rank-1 Minimal-Trace (`r_min`) 48-layer FP32 GDN Verify/Commit (`0` matrix
#      bytes written during Verify vs `576-864 MiB` in Python -> keeps 48 MiB SLC hot!).
#   4. Single-Command-Buffer GPU Commit + Chained `K = 1..3` Drafts + Exact Leviathan-Chen
#      Stochastic Sampling (`temperature`, `top_p`, `top_k`, `presence_penalty`).
# ==============================================================================

using Random

include(joinpath(@__DIR__, "cuckoo_27b_engine.jl"))

mutable struct Cuckoo27BMtpKVState
    max_seq::Int
    max_blks::Int
    poles_built::Int
    kv::TieredKVLayer27B
end

function alloc_mtp_kv_state_27b(max_seq::Int)::Cuckoo27BMtpKVState
    max_blks = max(1, (max_seq + 63) ÷ 64)
    @assert max_blks <= MAX_CAT0_BLKS_27B "max_seq=$max_seq exceeds MAX_CAT0_BLKS_27B"
    return Cuckoo27BMtpKVState(max_seq, max_blks, 0, alloc_tkv_layer_27b(max_seq, max_blks))
end

function reset_mtp_kv_state_27b!(ms::Cuckoo27BMtpKVState)
    ms.poles_built = 0
end

struct Cuckoo27BMtpScratch
    mtp_tok_ids::MtlShVec{Int32}          # [max_chunk]
    draft_out::MtlShVec{Int32}            # [4]
    fc_in::MtlVec{Float16}                # [max_chunk * 10240]
    u_hid::MtlVec{Float16}                # [max_chunk * 5120]
    kv_tmp::MtlVec{Float16}               # [max_chunk * 2048] (for M103 KV-only prefill!)
    u_chain::MtlVec{Float16}              # [5120]
    h_last::MtlVec{Float16}               # [4 * 5120]
    dn_kr_stack::Vector{MtlVec{Float32}}  # 48 x [4 * 48 * 128] (96 KiB/layer)
    dn_dv_stack::Vector{MtlVec{Float32}}  # 48 x [4 * 48 * 128] (96 KiB/layer)
    dn_dec_stack::Vector{MtlVec{Float32}} # 48 x [4 * 48]
    dn_ch_stack::Vector{MtlVec{Float32}}  # 48 x [4 * 30720] FP32
end

function alloc_mtp_scratch_27b(max_chunk::Int=256)::Cuckoo27BMtpScratch
    C = max_chunk
    t_sh = MtlShVec{Int32}(undef, C); fill!(t_sh, Int32(0))
    d_sh = MtlShVec{Int32}(undef, 4); fill!(d_sh, Int32(0))
    return Cuckoo27BMtpScratch(
        t_sh, d_sh,
        Metal.zeros(Float16, C * 2 * D_MODEL_27B),
        Metal.zeros(Float16, C * D_MODEL_27B),
        Metal.zeros(Float16, C * 2048),
        Metal.zeros(Float16, D_MODEL_27B),
        Metal.zeros(Float16, 4 * D_MODEL_27B),
        [Metal.zeros(Float32, 4 * DN_VAL_HEADS_27B * DN_HD_27B) for _ in 1:48],
        [Metal.zeros(Float32, 4 * DN_VAL_HEADS_27B * DN_HD_27B) for _ in 1:48],
        [Metal.zeros(Float32, 4 * DN_VAL_HEADS_27B) for _ in 1:48],
        [Metal.zeros(Float32, 4 * 3 * DN_QKV_DIM_27B) for _ in 1:48],
    )
end

mutable struct Cuckoo27BMtpEngine
    base::Cuckoo27BEngine
    mtp::Cuckoo27BMtpWeights
    mscr::Cuckoo27BMtpScratch
end

function Cuckoo27BMtpEngine(base::Cuckoo27BEngine, mtp_sph_path::AbstractString)
    mw   = load_cuckoo_27b_mtp_sph(mtp_sph_path, base.weights.lut16)
    mscr = alloc_mtp_scratch_27b(base.scratch.max_chunk)
    return Cuckoo27BMtpEngine(base, mw, mscr)
end

# ------------------------------------------------------------------------------
# 1. `M103` Exact Dominator KV-Only MTP Prefill Step (`0 .. Tp - 2`)
#    Skips `wq (63 MB) + SDPA + wo (31 MB) + w_gu (178 MB) + wd (89 MB)` (`0.0` ULP!)
# ------------------------------------------------------------------------------
@inline function _enc_mtp_prefill_kv_only!(
    meng::Cuckoo27BMtpEngine, enc::MTL.MTLComputeCommandEncoderInstance,
    st::Cuckoo27BKVState, mst::Cuckoo27BMtpKVState,
    tok_buf::MtlShVec{Int32}, h_prev_buf::MtlVec{Float16},
    mtp_pos::Int, Km::Int;
    cat0_sparse::Bool=false, tok_byte_off::Int=0, h_prev_byte_off::Int=0, build_poles::Bool=true,
)
    eng = meng.base; p = eng.pipes; w = eng.weights; mp = meng.mtp; ms = meng.mscr; s = eng.scratch
    max_seq_u  = UInt32(mst.max_seq)
    max_blks_u = UInt32(mst.max_blks)
    rope_pos   = mtp_pos + mp.rope_offset
    new_blks   = (mtp_pos + Km) >> 6
    build_cnt  = (cat0_sparse && build_poles) ? max(0, new_blks - mst.poles_built) : 0

    set_pso!(enc, p.mtp_prep_fc_in_rot64)
    set_buf!(enc, tok_buf, 1, tok_byte_off)
    set_buf!(enc, w.embed.w_u32, 2); set_buf!(enc, w.embed.sc_f16, 3)
    set_buf!(enc, h_prev_buf, 4, h_prev_byte_off)
    set_buf!(enc, mp.pre_emb_ln, 5); set_buf!(enc, mp.pre_hid_ln, 6)
    set_buf!(enc, ms.fc_in, 7)
    _arg1!(eng, enc, UInt32(mp.emb_first ? 1 : 0), 8)
    dispatch_tg!(enc, Km, 1, 256, 1)

    _enc_qmm!(eng, enc, ms.fc_in, mp.fc, ms.u_hid, Km)

    set_pso!(enc, p.rms_rot64_only)
    set_buf!(enc, ms.u_hid, 1); set_buf!(enc, mp.in_ln, 2); set_buf!(enc, s.xr, 3)
    dispatch_tg!(enc, Km, 1, 256, 1)

    # Project ONLY `[mtp.wk, mtp.wv]` (`2048` rows = `256` rblks, `n_kg = 80`) using zero-copy offset!
    kp = mp.w_qkv.parts[end]
    if Km <= 4
        pso = mp.w_kv_is_i8 ? (Km == 1 ? p.sph_qmv_swz8_i8_m1 : (Km == 2 ? p.sph_qmv_swz8_i8_m2 : (Km == 3 ? p.sph_qmv_swz8_i8_m3 : p.sph_qmv_swz8_i8_m4))) :
                              (Km == 1 ? p.sph_qmv_swz8_u4_m1 : (Km == 2 ? p.sph_qmv_swz8_u4_m2 : (Km == 3 ? p.sph_qmv_swz8_u4_m3 : p.sph_qmv_swz8_u4_m4)))
        set_pso!(enc, pso)
        set_buf!(enc, s.xr, 1)
        set_buf!(enc, kp.w_swz, 2, mp.w_kv_w_off)
        set_buf!(enc, kp.g_swz, 3, mp.w_kv_g_off)
        set_buf!(enc, ms.kv_tmp, 4)
        _arg4!(eng, enc, UInt32(256), UInt32(2048), UInt32(80), UInt32(2048), 5)
        dispatch_tg!(enc, 1, 128, 32, 2)
    else
        set_pso!(enc, mp.w_kv_is_i8 ? p.sph_prefill_swz8_i8 : p.sph_prefill_swz8_u4)
        set_buf!(enc, s.xr, 1)
        set_buf!(enc, kp.w_swz, 2, mp.w_kv_w_off)
        set_buf!(enc, kp.g_swz, 3, mp.w_kv_g_off)
        set_buf!(enc, ms.kv_tmp, 4)
        _arg4!(eng, enc, UInt32(256), UInt32(2048), UInt32(Km), UInt32(80), 5)
        _arg1!(eng, enc, UInt32(2048), 6)
        dispatch_tg!(enc, 64, (Km + 63) ÷ 64, 32, 4)
    end

    set_pso!(enc, p.fullattn_kv_only_write_tkv)
    set_buf!(enc, ms.kv_tmp, 1); set_buf!(enc, mp.kn, 2)
    set_buf!(enc, st.cos_tbl, 3); set_buf!(enc, st.sin_tbl, 4)
    set_buf!(enc, mst.kv.sink_k, 5); set_buf!(enc, mst.kv.sink_v, 6)
    set_buf!(enc, mst.kv.rec_k, 7);  set_buf!(enc, mst.kv.rec_v, 8)
    set_buf!(enc, mst.kv.k_code, 9); set_buf!(enc, mst.kv.k_sc, 10)
    set_buf!(enc, mst.kv.v_code, 11); set_buf!(enc, mst.kv.v_sc, 12)
    _arg4!(eng, enc, UInt32(mtp_pos), max_seq_u, UInt32(rope_pos), UInt32(0), 13)
    dispatch_tg!(enc, 4, Km, 256, 1)

    _enc_cat0_poles_tkv!(eng, enc, mst.kv, mst.poles_built, build_cnt, max_blks_u)
    return build_cnt, new_blks
end

# ------------------------------------------------------------------------------
# 2. Full MTP Layer Step (`Km = 1..4` Draft / Confirm)
# ------------------------------------------------------------------------------
@inline function _enc_mtp_step!(
    meng::Cuckoo27BMtpEngine, enc::MTL.MTLComputeCommandEncoderInstance,
    st::Cuckoo27BKVState, mst::Cuckoo27BMtpKVState,
    tok_buf::MtlShVec{Int32}, tok_byte_off::Int,
    h_prev_buf::MtlVec{Float16}, h_prev_byte_off::Int,
    mtp_pos::Int, Km::Int;
    cat0_sparse::Bool=false, build_poles_upto::Int=0,
    emit_logits::Bool=true, do_argmax::Bool=true,
    out_tok_buf::MtlShVec{Int32}=meng.mscr.draft_out, out_tok_idx::Int=0,
    save_last_u_to_chain::Bool=false,
)
    eng = meng.base; p = eng.pipes; w = eng.weights; mp = meng.mtp; ms = meng.mscr
    max_seq_u  = UInt32(mst.max_seq)
    max_blks_u = UInt32(mst.max_blks)
    rope_pos   = mtp_pos + mp.rope_offset
    new_blks   = build_poles_upto >> 6
    build_cnt  = cat0_sparse ? max(0, new_blks - mst.poles_built) : 0
    q_stride   = Km <= 4 ? UInt32(1) : UInt32(8)

    set_pso!(enc, p.mtp_prep_fc_in_rot64)
    set_buf!(enc, tok_buf, 1, tok_byte_off)
    set_buf!(enc, w.embed.w_u32, 2); set_buf!(enc, w.embed.sc_f16, 3)
    set_buf!(enc, h_prev_buf, 4, h_prev_byte_off)
    set_buf!(enc, mp.pre_emb_ln, 5); set_buf!(enc, mp.pre_hid_ln, 6)
    set_buf!(enc, ms.fc_in, 7)
    _arg1!(eng, enc, UInt32(mp.emb_first ? 1 : 0), 8)
    dispatch_tg!(enc, Km, 1, 256, 1)

    _enc_qmm!(eng, enc, ms.fc_in, mp.fc, ms.u_hid, Km)

    _enc_fullattn_sublayer!(
        eng, enc, ms.u_hid, mp.in_ln, mp.qn, mp.kn, mp.w_qkv, mp.wo,
        mst.kv, st.cos_tbl, st.sin_tbl,
        mtp_pos, rope_pos, Km, max_seq_u, max_blks_u,
        mst.poles_built, build_cnt, cat0_sparse, q_stride;
        poles_before_attn=(Km <= 4),
    )
    _enc_ffn!(eng, enc, ms.u_hid, mp.po_ln, mp.w_gu, mp.wd, Km)

    if save_last_u_to_chain
        set_pso!(enc, p.copy_rows_5120_f16)
        set_buf!(enc, ms.u_hid, 1); set_buf!(enc, ms.u_chain, 2)
        _arg4!(eng, enc, UInt32(Km - 1), UInt32(0), UInt32(D_MODEL_27B), UInt32(0), 3)
        dispatch_tg!(enc, 20, 1, 256, 1)
    end

    if emit_logits
        _enc_logits!(eng, enc, ms.u_hid, mp.norm, Km - 1, 1;
                     do_argmax=do_argmax, out_tok_buf=out_tok_buf, out_tok_off=out_tok_idx)
    end
    return build_cnt, new_blks
end

# ------------------------------------------------------------------------------
# 3. Exact Sparse Top-K / Top-P / Presence-Penalty Sampler
# ------------------------------------------------------------------------------
function _sample_topk_probs_27b(
    lg_ptr::Ptr{Float32}, row_idx::Int,
    temperature::Float64, top_p::Float64, top_k::Int,
    presence_penalty::Float64, seen::Set{Int32}, rng::AbstractRNG;
    need_dict::Bool=false,
)
    base    = row_idx * VOCAB_SIZE_27B
    has_pen = (presence_penalty != 0.0) && !isempty(seen)
    pen_f32 = Float32(presence_penalty)

    # Apply presence_penalty strictly to |seen| entries (~0.002 ms) instead of 248K Set lookups!
    saved_idx = has_pen ? Vector{Int}(undef, length(seen)) : Int[]
    saved_val = has_pen ? Vector{Float32}(undef, length(seen)) : Float32[]
    if has_pen
        k_s = 0
        @inbounds for tid in seen
            ti = Int(tid)
            if 0 <= ti < VOCAB_SIZE_27B
                k_s += 1
                p = base + ti + 1
                ov = unsafe_load(lg_ptr, p)
                saved_idx[k_s] = p
                saved_val[k_s] = ov
                unsafe_store!(lg_ptr, ov - pen_f32, p)
            end
        end
        if k_s != length(saved_idx)
            resize!(saved_idx, k_s)
            resize!(saved_val, k_s)
        end
    end

    local k_cap::Int, vals::Vector{Float32}, ord::Vector{Int}, idxs_s::Vector{Int32}
    try
        if top_k <= 0 || top_k >= VOCAB_SIZE_27B
            k_cap = VOCAB_SIZE_27B
            vals  = Vector{Float32}(undef, VOCAB_SIZE_27B)
            @inbounds for v_i in 0:(VOCAB_SIZE_27B - 1)
                vals[v_i + 1] = unsafe_load(lg_ptr, base + v_i + 1)
            end
            ord    = sortperm(vals; rev=true)
            idxs_s = Int32[Int32(ord[i] - 1) for i in 1:k_cap]
        else
            k_cap   = top_k
            vals    = fill(-1.0f30, k_cap)
            idxs    = zeros(Int32, k_cap)
            min_v   = -1.0f30
            min_pos = 1
            @inbounds for v_i in 0:(VOCAB_SIZE_27B - 1)
                lv = unsafe_load(lg_ptr, base + v_i + 1)
                if lv > min_v
                    vals[min_pos] = lv
                    idxs[min_pos] = Int32(v_i)
                    mv = vals[1]; mp = 1
                    for j in 2:k_cap
                        if vals[j] < mv
                            mv = vals[j]; mp = j
                        end
                    end
                    min_v = mv; min_pos = mp
                end
            end
            ord    = sortperm(vals; rev=true)
            idxs_s = idxs[ord]
        end
    finally
        if has_pen
            @inbounds for i in eachindex(saved_idx)
                unsafe_store!(lg_ptr, saved_val[i], saved_idx[i])
            end
        end
    end

    if temperature <= 1e-7
        picked = idxs_s[1]
        probs  = Float64[1.0]
        idxs1  = Int32[picked]
        p_dict = need_dict ? Dict{Int32,Float64}(picked => 1.0) : Dict{Int32,Float64}()
        return picked, idxs1, probs, p_dict
    end

    inv_t = 1.0 / temperature
    mx_raw = Float64(vals[ord[1]])
    probs = Float64[exp((Float64(vals[ord[i]]) - mx_raw) * inv_t) for i in 1:k_cap]
    probs ./= sum(probs)

    if 0.0 < top_p < 1.0
        cs  = 0.0
        cut = k_cap
        for i in 1:k_cap
            cs += probs[i]
            if cs >= top_p
                cut = i
                break
            end
        end
        resize!(idxs_s, cut)
        resize!(probs, cut)
        probs ./= sum(probs)
    end

    u      = rand(rng)
    cs     = 0.0
    picked = idxs_s[end]
    for i in eachindex(probs)
        cs += probs[i]
        if u <= cs
            picked = idxs_s[i]
            break
        end
    end

    p_dict = need_dict ? Dict{Int32,Float64}(idxs_s[i] => probs[i] for i in eachindex(idxs_s)) : Dict{Int32,Float64}()
    return picked, idxs_s, probs, p_dict
end

# ------------------------------------------------------------------------------
# 4. Single-Command-Buffer 64-Layer `Kt = 2..4` Speculative Verify Pass
# ------------------------------------------------------------------------------
function _verify_step_kt_27b!(
    meng::Cuckoo27BMtpEngine, st::Cuckoo27BKVState,
    in_toks::Vector{Int32}, pos_cur::Int, Kt::Int;
    cat0_sparse::Bool=false, is_greedy::Bool=true,
    steer::Union{Nothing,SteerSpec27B}=nothing, step_base::Int=1,
)
    eng = meng.base; p = eng.pipes; w = eng.weights; s = eng.scratch; ms = meng.mscr
    max_seq_u  = UInt32(st.max_seq)
    max_blks_u = UInt32(st.max_blks)
    Kt_u       = UInt32(Kt)

    # CAT(0) Pole Commit Invariant: only build poles up to `pos_cur + 1`!
    conf_len  = pos_cur + 1
    new_blks  = conf_len >> 6
    build_cnt = cat0_sparse ? max(0, new_blks - st.poles_built) : 0

    t_ptr = _sh_ptr(Int32, s.tok_ids)
    @inbounds for j in 1:Kt
        unsafe_store!(t_ptr, in_toks[j], j)
    end
    if steer !== nothing && steer.has_steer
        update_steer_decode_cs!(steer, step_base, Kt)
    end

    cb  = MTL.MTLCommandBuffer(eng.queue)
    enc = MTL.MTLComputeCommandEncoder(cb)
    try
        set_pso!(enc, p.embed_lookup_rot64)
        set_buf!(enc, s.tok_ids, 1); set_buf!(enc, w.embed.w_u32, 2); set_buf!(enc, w.embed.sc_f16, 3); set_buf!(enc, s.h, 4)
        dispatch_tg!(enc, 80, Kt, 64, 1)

        @inbounds for l in 1:N_LAYERS_27B
            sub = w.layer_subidx[l]
            if w.is_full[l]
                fl = w.full_layers[sub]
                _enc_fullattn_sublayer!(
                    eng, enc, s.h, fl.in_ln, fl.qn, fl.kn, fl.w_qkv, fl.wo,
                    st.kv_layers[sub], st.cos_tbl, st.sin_tbl,
                    pos_cur, pos_cur, Kt, max_seq_u, max_blks_u,
                    st.poles_built, build_cnt, cat0_sparse, UInt32(1);
                    poles_before_attn=true,
                )
                _enc_ffn!(eng, enc, s.h, fl.po_ln, fl.w_gu, fl.wd, Kt)
                if steer !== nothing && steer.has_steer && @inbounds(steer.steer_active[l])
                    _enc_steer_decode!(eng, enc, s.h, l, Kt, steer)
                end
            else
                gl = w.gdn_layers[sub]
                set_pso!(enc, p.rms_rot64_f32_f16)
                set_buf!(enc, s.h, 1); set_buf!(enc, gl.in_ln, 2); set_buf!(enc, s.x_f32, 3); set_buf!(enc, s.xr, 4)
                dispatch_tg!(enc, Kt, 1, 256, 1)

                _enc_qmm!(eng, enc, s.xr, gl.w_qkvz, s.qkvz, Kt)

                set_pso!(enc, p.dn_ab_proj_m1)
                set_buf!(enc, s.x_f32, 1); set_buf!(enc, gl.w_ab, 2); set_buf!(enc, s.ab, 3)
                dispatch_tg!(enc, 96, Kt, 128, 1)

                set_pso!(enc, p.dn_conv_silu_verify_k)
                set_buf!(enc, s.qkvz, 1); set_buf!(enc, st.dn_conv[sub], 2); set_buf!(enc, gl.cw, 3)
                set_buf!(enc, s.ca, 4); set_buf!(enc, ms.dn_ch_stack[sub], 5); _arg1!(eng, enc, Kt_u, 6)
                dispatch_tg!(enc, 40, 1, 256, 1)

                set_pso!(enc, p.dn_prep_qk_db)
                set_buf!(enc, s.ca, 1); set_buf!(enc, s.ab, 2); set_buf!(enc, gl.dt_b, 3); set_buf!(enc, gl.neg_exp_A, 4)
                set_buf!(enc, s.qr, 5); set_buf!(enc, ms.dn_kr_stack[sub], 6); set_buf!(enc, s.vr, 7); set_buf!(enc, ms.dn_dec_stack[sub], 8); set_buf!(enc, s.bet, 9)
                dispatch_tg!(enc, 48, Kt, 128, 1)

                set_pso!(enc, p.dn_verify_recurrence_k)
                set_buf!(enc, st.dn_S[sub], 1); set_buf!(enc, s.qr, 2); set_buf!(enc, ms.dn_kr_stack[sub], 3); set_buf!(enc, s.vr, 4)
                set_buf!(enc, ms.dn_dec_stack[sub], 5); set_buf!(enc, s.bet, 6)
                set_buf!(enc, ms.dn_dv_stack[sub], 7); set_buf!(enc, s.ot, 8); _arg1!(eng, enc, Kt_u, 9)
                dispatch_tg!(enc, 4, 48, 128, 1)

                set_pso!(enc, p.dn_post_gate_rot64)
                set_buf!(enc, s.ot, 1); set_buf!(enc, s.qkvz, 2); set_buf!(enc, gl.la_n, 3); set_buf!(enc, s.xr, 4)
                dispatch_tg!(enc, 48, Kt, 128, 1)

                _enc_qmm!(eng, enc, s.xr, gl.wout, s.y_tmp, Kt)
                _enc_ffn!(eng, enc, s.h, gl.po_ln, gl.w_gu, gl.wd, Kt)
                if steer !== nothing && steer.has_steer && @inbounds(steer.steer_active[l])
                    _enc_steer_decode!(eng, enc, s.h, l, Kt, steer)
                end
            end
        end

        _enc_logits!(eng, enc, s.h, w.final_ln, 0, Kt; do_argmax=is_greedy)
    finally
        close(enc)
    end

    MTL.commit!(cb)
    MTL.wait_completed(cb)
    if build_cnt > 0
        st.poles_built = new_blks
    end
end

# ------------------------------------------------------------------------------
# 5. Single-Command-Buffer 48-GDN + 16-CAT(0) Commit + Chained `K` MTP Drafts
# ------------------------------------------------------------------------------
@inline function _enc_commit_main_27b!(
    meng::Cuckoo27BMtpEngine, enc::MTL.MTLComputeCommandEncoderInstance,
    st::Cuckoo27BKVState, commit_dn_pick::Int, main_build::Int, max_blks_u::UInt32,
)
    eng = meng.base; p = eng.pipes; ms = meng.mscr
    if commit_dn_pick >= 0
        pick_u = UInt32(commit_dn_pick)
        @inbounds for sub in 1:48
            set_pso!(enc, p.dn_commit_state)
            set_buf!(enc, st.dn_S[sub], 1)
            set_buf!(enc, ms.dn_kr_stack[sub], 2); set_buf!(enc, ms.dn_dv_stack[sub], 3); set_buf!(enc, ms.dn_dec_stack[sub], 4)
            set_buf!(enc, ms.dn_ch_stack[sub], 5); set_buf!(enc, st.dn_conv[sub], 6)
            _arg1!(eng, enc, pick_u, 7)
            dispatch_tg!(enc, 4, 48, 128, 1)
        end
    end
    if main_build > 0
        @inbounds for sub in 1:16
            _enc_cat0_poles_tkv!(eng, enc, st.kv_layers[sub], st.poles_built, main_build, max_blks_u)
        end
    end
end

function _commit_and_draft_k_27b!(
    meng::Cuckoo27BMtpEngine, st::Cuckoo27BKVState, mst::Cuckoo27BMtpKVState,
    new_emitted::Vector{Int32}, h_src_buf::MtlVec{Float16}, mtp_pos_start::Int,
    K::Int; commit_dn_pick::Int=-1, main_confirmed_len::Int=0,
    cat0_sparse::Bool=false, is_greedy::Bool=true,
    temperature::Float64=0.0, top_p::Float64=0.95, top_k::Int=20,
    presence_penalty::Float64=0.0, seen_ids::Set{Int32}=Set{Int32}(),
    rng_mtp::AbstractRNG=Random.default_rng(),
)
    eng = meng.base; s = eng.scratch; ms = meng.mscr
    n_adv  = length(new_emitted)
    mt_ptr = _sh_ptr(Int32, ms.mtp_tok_ids)
    @inbounds for i in 1:n_adv
        unsafe_store!(mt_ptr, new_emitted[i], i)
    end

    main_new_blks = main_confirmed_len >> 6
    main_build    = (cat0_sparse && main_confirmed_len > 0) ? max(0, main_new_blks - st.poles_built) : 0
    max_blks_u    = UInt32(st.max_blks)

    if is_greedy
        cb  = MTL.MTLCommandBuffer(eng.queue)
        enc = MTL.MTLComputeCommandEncoder(cb)
        mtp_b_cnt, mtp_new_b = 0, 0
        try
            _enc_commit_main_27b!(meng, enc, st, commit_dn_pick, main_build, max_blks_u)

            if n_adv > 1
                _enc_mtp_prefill_kv_only!(
                    meng, enc, st, mst,
                    ms.mtp_tok_ids, h_src_buf,
                    mtp_pos_start, n_adv - 1;
                    cat0_sparse=cat0_sparse, build_poles=false,
                )
            end
            last_idx = n_adv - 1
            mtp_b_cnt, mtp_new_b = _enc_mtp_step!(
                meng, enc, st, mst,
                ms.mtp_tok_ids, last_idx * sizeof(Int32),
                h_src_buf, last_idx * D_MODEL_27B * sizeof(Float16),
                mtp_pos_start + last_idx, 1;
                cat0_sparse=cat0_sparse, build_poles_upto=(mtp_pos_start + n_adv),
                emit_logits=true, do_argmax=true,
                out_tok_buf=ms.draft_out, out_tok_idx=0,
                save_last_u_to_chain=(K > 1),
            )

            cur_mpos = mtp_pos_start + n_adv
            for dk in 2:K
                _enc_mtp_step!(
                    meng, enc, st, mst,
                    ms.draft_out, (dk - 2) * sizeof(Int32), ms.u_chain, 0,
                    cur_mpos, 1;
                    cat0_sparse=cat0_sparse, build_poles_upto=0,
                    emit_logits=true, do_argmax=true,
                    out_tok_buf=ms.draft_out, out_tok_idx=(dk - 1),
                    save_last_u_to_chain=(dk < K),
                )
                cur_mpos += 1
            end
        finally
            close(enc)
        end
        MTL.commit!(cb)
        MTL.wait_completed(cb)
        if main_build > 0; st.poles_built = main_new_blks; end
        if mtp_b_cnt > 0;  mst.poles_built = mtp_new_b;    end

        d_ptr  = _sh_ptr(Int32, ms.draft_out)
        drafts = Int32[unsafe_load(d_ptr, dk) for dk in 1:K]
        return drafts, Vector{Dict{Int32,Float64}}()
    else
        drafts   = Int32[]
        d_probs  = Vector{Dict{Int32,Float64}}(undef, K)
        seen_d   = copy(seen_ids)
        lg_ptr   = _sh_ptr(Float32, s.logits)
        cur_mpos = mtp_pos_start

        for dk in 1:K
            cb  = MTL.MTLCommandBuffer(eng.queue)
            enc = MTL.MTLComputeCommandEncoder(cb)
            mtp_b_cnt, mtp_new_b = 0, 0
            try
                if dk == 1
                    _enc_commit_main_27b!(meng, enc, st, commit_dn_pick, main_build, max_blks_u)
                    if n_adv > 1
                        _enc_mtp_prefill_kv_only!(
                            meng, enc, st, mst,
                            ms.mtp_tok_ids, h_src_buf,
                            cur_mpos, n_adv - 1;
                            cat0_sparse=cat0_sparse, build_poles=false,
                        )
                    end
                    last_idx = n_adv - 1
                    mtp_b_cnt, mtp_new_b = _enc_mtp_step!(
                        meng, enc, st, mst,
                        ms.mtp_tok_ids, last_idx * sizeof(Int32),
                        h_src_buf, last_idx * D_MODEL_27B * sizeof(Float16),
                        cur_mpos + last_idx, 1;
                        cat0_sparse=cat0_sparse, build_poles_upto=(cur_mpos + n_adv),
                        emit_logits=true, do_argmax=false, save_last_u_to_chain=(K > 1),
                    )
                    cur_mpos += n_adv
                else
                    unsafe_store!(mt_ptr, drafts[end], 1)
                    _enc_mtp_step!(
                        meng, enc, st, mst,
                        ms.mtp_tok_ids, 0, ms.u_chain, 0,
                        cur_mpos, 1;
                        cat0_sparse=cat0_sparse, build_poles_upto=0,
                        emit_logits=true, do_argmax=false, save_last_u_to_chain=(dk < K),
                    )
                    cur_mpos += 1
                end
            finally
                close(enc)
            end
            MTL.commit!(cb)
            MTL.wait_completed(cb)
            if dk == 1
                if main_build > 0; st.poles_built = main_new_blks; end
                if mtp_b_cnt > 0;  mst.poles_built = mtp_new_b;    end
            end

            dt, _, _, p_dict = _sample_topk_probs_27b(lg_ptr, 0, temperature, top_p, top_k, presence_penalty, seen_d, rng_mtp; need_dict=true)
            push!(drafts, dt)
            d_probs[dk] = p_dict
            push!(seen_d, dt)
        end
        return drafts, d_probs
    end
end

@inline function _commit_main_now_27b!(meng::Cuckoo27BMtpEngine, kv::Cuckoo27BKVState, n_acc::Int, pos_cur::Int, cat0_sparse::Bool)
    eng = meng.base
    main_nb  = (pos_cur + n_acc + 1) >> 6
    main_bld = cat0_sparse ? max(0, main_nb - kv.poles_built) : 0
    cb  = MTL.MTLCommandBuffer(eng.queue)
    enc = MTL.MTLComputeCommandEncoder(cb)
    try
        _enc_commit_main_27b!(meng, enc, kv, n_acc, main_bld, UInt32(kv.max_blks))
    finally
        close(enc)
    end
    MTL.commit!(cb); MTL.wait_completed(cb)
    if main_bld > 0; kv.poles_built = main_nb; end
end
function generate_mtp_ids_27b(
    meng::Cuckoo27BMtpEngine, pids::Vector{Int32};
    draft_steps::Int=2, max_new_tokens::Int=64, chunk_size::Int=256,
    cat0_sparse::Bool=false, ignore_eos::Bool=false,
    temperature::Float64=0.0, top_p::Float64=0.95, top_k::Int=20,
    presence_penalty::Float64=0.0, seed::Int=42, tail_guard::Int=64,
    commit_on_exit::Bool=false,
    st::Union{Nothing,Cuckoo27BKVState}=nothing,
    mst::Union{Nothing,Cuckoo27BMtpKVState}=nothing,
    skip_prefill::Bool=false, initial_tok::Int32=Int32(0), initial_pos::Int=0,
    steer::Union{Nothing,SteerSpec27B}=nothing,
    on_tokens=nothing, abort_fn=nothing,
)
    K = draft_steps
    @assert 1 <= K <= 3 "Supported draft_steps K in 1..3, got $K"
    @assert max_new_tokens >= 1 "max_new_tokens must be >= 1, got $max_new_tokens"
    if !skip_prefill
        @assert length(pids) >= 1 "pids must be non-empty when skip_prefill=false"
    else
        @assert 0 <= Int(initial_tok) < VOCAB_SIZE_27B "initial_tok=$initial_tok out of vocab bounds"
        @assert initial_pos >= 1 "initial_pos must be >= 1 when skip_prefill=true"
    end
    Kt = K + 1
    is_greedy = (temperature <= 1e-7 && presence_penalty == 0.0)

    eng = meng.base; p = eng.pipes; s = eng.scratch; ms = meng.mscr
    Tp  = skip_prefill ? initial_pos : length(pids)
    req_seq = Tp + max_new_tokens + 24

    kv  = isnothing(st)  ? alloc_kv_state_27b(req_seq)     : st
    mkv = isnothing(mst) ? alloc_mtp_kv_state_27b(req_seq) : mst
    @assert kv.max_seq >= Tp + max_new_tokens + K + 4
    @assert mkv.max_seq >= Tp + max_new_tokens + K + 4
    if !skip_prefill
        if !isnothing(st);  reset_kv_state_27b!(kv);      end
        if !isnothing(mst); reset_mtp_kv_state_27b!(mkv); end
    end

    rng      = MersenneTwister(seed)
    rng_mtp  = MersenneTwister(seed + 7919)
    seen_ids = Set{Int32}()

    prefill_s   = 1e-6
    tok_cur     = initial_tok
    was_aborted = false
    if !skip_prefill
        t_p0   = time()
        mt_ptr = _sh_ptr(Int32, ms.mtp_tok_ids)

        nxt0, _ = prefill_chunked!(
            eng, kv, pids;
            chunk_size=chunk_size, cat0_sparse=cat0_sparse, tail_guard=tail_guard,
            return_logits=false, do_argmax=is_greedy,
            steer=steer, abort_fn=abort_fn,
            chunk_hook = function (enc, off, c0, Tc, is_last)
                n_ready = min(Tc, (Tp - 1) - c0)
                if n_ready > 0
                    @inbounds for i in 1:n_ready
                        unsafe_store!(mt_ptr, pids[off + i + 1], i)
                    end
                    bc, nb = _enc_mtp_prefill_kv_only!(
                        meng, enc, kv, mkv,
                        ms.mtp_tok_ids, s.h, c0, n_ready;
                        cat0_sparse=cat0_sparse,
                    )
                    if bc > 0
                        mkv.poles_built = nb
                    end
                end
                if is_last
                    set_pso!(enc, p.copy_rows_5120_f16)
                    set_buf!(enc, s.h, 1); set_buf!(enc, ms.h_last, 2)
                    _arg4!(eng, enc, UInt32(Tc - 1), UInt32(0), UInt32(D_MODEL_27B), UInt32(0), 3)
                    dispatch_tg!(enc, 20, 1, 256, 1)
                end
            end,
        )
        prefill_s = max(1e-6, time() - t_p0)
        if nxt0 < Int32(0) || (abort_fn !== nothing && abort_fn())
            return (
                gen_ids=Int32[], prefill_tokens=Tp, prefill_s=prefill_s, prefill_tok_s=Tp/prefill_s,
                decode_tokens=0, decode_s=0.0, decode_tok_s=0.0, hit_eos=false, aborted=true,
                draft_steps=K, mtp_accepted=0, mtp_drafted=0, mtp_accept_rate=0.0, avg_toks_per_step=0.0,
                verify_steps=0,
            )
        end

        lg_ptr = _sh_ptr(Float32, s.logits)
        tok_cur = if is_greedy
            nxt0
        else
            tc, _, _, _ = _sample_topk_probs_27b(lg_ptr, 0, temperature, top_p, top_k, presence_penalty, seen_ids, rng; need_dict=false)
            tc
        end
    end

    gen = Int32[]
    if !ignore_eos && (tok_cur == STOP_ID_1_27B || tok_cur == STOP_ID_2_27B)
        return (
            gen_ids=gen, prefill_tokens=Tp, prefill_s=prefill_s, prefill_tok_s=Tp/prefill_s,
            decode_tokens=0, decode_s=0.0, decode_tok_s=0.0, hit_eos=true, aborted=false,
            draft_steps=K, mtp_accepted=0, mtp_drafted=0, mtp_accept_rate=0.0, avg_toks_per_step=0.0,
            verify_steps=0,
        )
    end
    push!(gen, tok_cur)
    push!(seen_ids, tok_cur)
    if on_tokens !== nothing
        keep_go = on_tokens(Int32[tok_cur], 1, 0, 0.0)
        if keep_go === false
            return (
                gen_ids=gen, prefill_tokens=Tp, prefill_s=prefill_s, prefill_tok_s=Tp/prefill_s,
                decode_tokens=0, decode_s=0.0, decode_tok_s=0.0, hit_eos=false, aborted=(abort_fn !== nothing && abort_fn()),
                draft_steps=K, mtp_accepted=0, mtp_drafted=0, mtp_accept_rate=0.0, avg_toks_per_step=0.0,
                verify_steps=0,
            )
        end
    end
    if max_new_tokens <= 1
        return (
            gen_ids=gen, prefill_tokens=Tp, prefill_s=prefill_s, prefill_tok_s=Tp/prefill_s,
            decode_tokens=0, decode_s=0.0, decode_tok_s=0.0, hit_eos=false, aborted=false,
            draft_steps=K, mtp_accepted=0, mtp_drafted=0, mtp_accept_rate=0.0, avg_toks_per_step=0.0,
            verify_steps=0,
        )
    end

    t_d0 = time()
    draft_toks, draft_probs = _commit_and_draft_k_27b!(
        meng, kv, mkv, Int32[tok_cur], ms.h_last, Tp - 1, K;
        commit_dn_pick=-1, main_confirmed_len=Tp,
        cat0_sparse=cat0_sparse, is_greedy=is_greedy,
        temperature=temperature, top_p=top_p, top_k=top_k,
        presence_penalty=presence_penalty, seen_ids=seen_ids, rng_mtp=rng_mtp,
    )

    pos_cur      = Tp
    mtp_accepted = 0
    mtp_drafted  = 0
    verify_steps = 0
    hit_eos      = false
    in_toks      = Vector{Int32}(undef, Kt)
    new_emitted  = Int32[]; sizehint!(new_emitted, Kt)
    out_ptr      = _sh_ptr(Int32, s.out_tok)
    lg_ptr       = _sh_ptr(Float32, s.logits)

    while length(gen) < max_new_tokens
        if abort_fn !== nothing && abort_fn()
            was_aborted = true
            break
        end
        verify_steps += 1
        in_toks[1] = tok_cur
        @inbounds for j in 1:K
            in_toks[j + 1] = draft_toks[j]
        end

        _verify_step_kt_27b!(
            meng, kv, in_toks, pos_cur, Kt;
            cat0_sparse=cat0_sparse, is_greedy=is_greedy,
            steer=steer, step_base=length(gen),
        )

        empty!(new_emitted)
        n_acc   = 0
        stopped = false

        for j in 1:K
            mtp_drafted += 1
            dt_j = draft_toks[j]
            if is_greedy
                t_m  = unsafe_load(out_ptr, j)
                ok_j = (dt_j == t_m)
                if ok_j
                    mtp_accepted += 1
                    n_acc += 1
                    if !ignore_eos && (dt_j == STOP_ID_1_27B || dt_j == STOP_ID_2_27B)
                        hit_eos = true; stopped = true; break
                    end
                    push!(gen, dt_j); push!(new_emitted, dt_j); push!(seen_ids, dt_j)
                    if length(gen) >= max_new_tokens
                        stopped = true; break
                    end
                else
                    if !ignore_eos && (t_m == STOP_ID_1_27B || t_m == STOP_ID_2_27B)
                        hit_eos = true; stopped = true; break
                    end
                    push!(gen, t_m); push!(new_emitted, t_m); push!(seen_ids, t_m)
                    if length(gen) >= max_new_tokens
                        stopped = true; break
                    end
                    break
                end
            else
                _, ids_m, probs_m, p_m_dict = _sample_topk_probs_27b(
                    lg_ptr, j - 1, temperature, top_p, top_k, presence_penalty, seen_ids, rng; need_dict=true
                )
                p_q_dict = draft_probs[j]
                p_m_dt   = get(p_m_dict, dt_j, 0.0)
                p_q_dt   = max(get(p_q_dict, dt_j, 0.0), 1e-12)
                if rand(rng) < min(1.0, p_m_dt / p_q_dt)
                    mtp_accepted += 1
                    n_acc += 1
                    if !ignore_eos && (dt_j == STOP_ID_1_27B || dt_j == STOP_ID_2_27B)
                        hit_eos = true; stopped = true; break
                    end
                    push!(gen, dt_j); push!(new_emitted, dt_j); push!(seen_ids, dt_j)
                    if length(gen) >= max_new_tokens
                        stopped = true; break
                    end
                else
                    res_p = Float64[max(0.0, probs_m[i] - get(p_q_dict, ids_m[i], 0.0)) for i in eachindex(ids_m)]
                    s_res = sum(res_p)
                    t_corr = if s_res > 1e-12
                        res_p ./= s_res
                        u_r = rand(rng); cs_r = 0.0; pick_r = ids_m[end]
                        for i in eachindex(res_p)
                            cs_r += res_p[i]
                            if u_r <= cs_r
                                pick_r = ids_m[i]; break
                            end
                        end
                        pick_r
                    else
                        ids_m[1]
                    end
                    if !ignore_eos && (t_corr == STOP_ID_1_27B || t_corr == STOP_ID_2_27B)
                        hit_eos = true; stopped = true; break
                    end
                    push!(gen, t_corr); push!(new_emitted, t_corr); push!(seen_ids, t_corr)
                    if length(gen) >= max_new_tokens
                        stopped = true; break
                    end
                    break
                end
            end
        end

        if stopped
            if on_tokens !== nothing && !isempty(new_emitted)
                on_tokens(new_emitted, length(gen), verify_steps, max(1e-6, time() - t_d0))
            end
            if commit_on_exit
                _commit_main_now_27b!(meng, kv, n_acc, pos_cur, cat0_sparse)
            end
            break
        end

        if n_acc == K
            t_bonus = if is_greedy
                unsafe_load(out_ptr, Kt)
            else
                tb, _, _, _ = _sample_topk_probs_27b(lg_ptr, K, temperature, top_p, top_k, presence_penalty, seen_ids, rng; need_dict=false)
                tb
            end
            if !ignore_eos && (t_bonus == STOP_ID_1_27B || t_bonus == STOP_ID_2_27B)
                hit_eos = true
                if on_tokens !== nothing && !isempty(new_emitted)
                    on_tokens(new_emitted, length(gen), verify_steps, max(1e-6, time() - t_d0))
                end
                if commit_on_exit
                    _commit_main_now_27b!(meng, kv, n_acc, pos_cur, cat0_sparse)
                end
                break
            end
            push!(gen, t_bonus); push!(new_emitted, t_bonus); push!(seen_ids, t_bonus)
            if length(gen) >= max_new_tokens
                if on_tokens !== nothing && !isempty(new_emitted)
                    on_tokens(new_emitted, length(gen), verify_steps, max(1e-6, time() - t_d0))
                end
                if commit_on_exit
                    _commit_main_now_27b!(meng, kv, n_acc, pos_cur, cat0_sparse)
                end
                break
            end
        end

        if on_tokens !== nothing && !isempty(new_emitted)
            keep_go = on_tokens(new_emitted, length(gen), verify_steps, max(1e-6, time() - t_d0))
            if keep_go === false
                if abort_fn !== nothing && abort_fn()
                    was_aborted = true
                end
                if commit_on_exit
                    _commit_main_now_27b!(meng, kv, n_acc, pos_cur, cat0_sparse)
                end
                break
            end
        end
        if abort_fn !== nothing && abort_fn()
            was_aborted = true
            if commit_on_exit
                _commit_main_now_27b!(meng, kv, n_acc, pos_cur, cat0_sparse)
            end
            break
        end

        n_adv   = length(new_emitted)
        tok_cur = new_emitted[end]

        draft_toks, draft_probs = _commit_and_draft_k_27b!(
            meng, kv, mkv, new_emitted, s.h, pos_cur, K;
            commit_dn_pick=n_acc, main_confirmed_len=(pos_cur + n_adv),
            cat0_sparse=cat0_sparse, is_greedy=is_greedy,
            temperature=temperature, top_p=top_p, top_k=top_k,
            presence_penalty=presence_penalty, seen_ids=seen_ids, rng_mtp=rng_mtp,
        )
        pos_cur += n_adv
    end

    decode_s = max(1e-6, time() - t_d0)
    dec_toks = max(0, length(gen) - 1)
    return (
        gen_ids           = gen,
        prefill_tokens    = Tp,
        prefill_s         = prefill_s,
        prefill_tok_s     = Tp / prefill_s,
        decode_tokens     = dec_toks,
        decode_s          = decode_s,
        decode_tok_s      = dec_toks > 0 ? dec_toks / decode_s : 0.0,
        hit_eos           = hit_eos,
        aborted           = was_aborted,
        draft_steps       = K,
        mtp_accepted      = mtp_accepted,
        mtp_drafted       = mtp_drafted,
        mtp_accept_rate   = mtp_drafted > 0 ? round(mtp_accepted / mtp_drafted, digits=4) : 0.0,
        avg_toks_per_step = verify_steps > 0 ? round(dec_toks / verify_steps, digits=3) : 0.0,
        verify_steps      = verify_steps,
    )
end
