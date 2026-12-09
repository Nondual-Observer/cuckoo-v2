#!/usr/bin/env julia
# cuckoo_27b_chat_worker.jl
# ==============================================================================
# Persistent Julia + Apple Metal (custom MSL) NDJSON Streaming Worker.
#
# Runs `Qwen3.8-27B Cuckoo v2` (`v35_148G_SGNE49.sph` + `MTP_v35_S255_FP16.sph`)
# natively on Metal with:
#   - FullAttn-ONLY Geodesic Steering (`||h|| = const`, L07..L55)
#   - Lossless MTP Speculative Decode (`K = 2`, greedy & stochastic `T, top_p, top_k, pp`)
#   - Paley Type-II `H_64 (+) R_192` + `CAT(0) v2` 2-Pole 32-tok `m_H` (Fair Round-Robin Top-64)
#   - Live per-step token streaming + fast file-flag abort + instant process unload
#
# Protocol: NDJSON over stdin/stdout with `@J27B@` prefix on protocol lines so
# diagnostic prints from loader/compiler never break JSON parsing.
# ==============================================================================

using JSON

include(joinpath(@__DIR__, "cuckoo_27b_mtp.jl"))

const PROTO_PREFIX = "@J27B@"

@inline function emit_proto(obj)
    println(stdout, PROTO_PREFIX, JSON.json(obj))
    flush(stdout)
end

function _parse_cli(args::Vector{String})
    sph_path = "./weights/Qwen38_27B_v35_148G_SGNE49.sph"
    mtp_path = "./weights/MTP_Qwen38_27B_v35_S255_FP16.sph"
    init_seq = 16384
    for a in args
        if startswith(a, "--sph=")
            sph_path = a[7:end]
        elseif startswith(a, "--mtp=")
            mtp_path = a[7:end]
        elseif startswith(a, "--init-seq=")
            init_seq = parse(Int, a[12:end])
        end
    end
    return sph_path, mtp_path, init_seq
end

function _load_steer_into!(sp::SteerSpec27B, steer_bin::String, meta::AbstractDict)
    alpha_geo = Float32(get(meta, "alpha_geo", 0.26))
    theta_cap = Float32(get(meta, "theta_cap", 0.28))
    env_tau   = Float32(get(meta, "env_tau",   16.0))
    env_floor = Float32(get(meta, "env_floor", 0.50))
    clear_steer_spec!(sp; alpha_geo=alpha_geo, theta_cap=theta_cap, env_tau=env_tau, env_floor=env_floor)

    steer_layers = Int[Int(x) for x in get(meta, "steer_layers", Any[])]
    steer_effs   = Float32[Float32(x) for x in get(meta, "steer_effs", Any[])]
    aux_layers = Int[Int(x) for x in get(meta, "aux_layers", Any[])]
    aux_effs   = Float32[Float32(x) for x in get(meta, "aux_effs", Any[])]

    n_st = length(steer_layers)
    n_mn = length(aux_layers)
    if (n_st == 0 && n_mn == 0) || isempty(steer_bin) || !isfile(steer_bin)
        return false
    end

    @assert n_st == length(steer_effs) && n_mn == length(aux_effs) "Steering metadata length mismatch"
    total_vecs = n_st + n_mn
    raw = Vector{Float32}(undef, total_vecs * D_MODEL_27B)
    open(steer_bin, "r") do io
        read!(io, raw)
    end

    off = 0
    for i in 1:n_st
        v = @view raw[(off + 1):(off + D_MODEL_27B)]
        # steer_layers are 0-indexed from Python atlas -> 1-indexed in Julia
        set_steer_layer!(sp, steer_layers[i] + 1, v, steer_effs[i]; is_aux=false, prefill_gain=1.0f0)
        off += D_MODEL_27B
    end
    for i in 1:n_mn
        v = @view raw[(off + 1):(off + D_MODEL_27B)]
        set_steer_layer!(sp, aux_layers[i] + 1, v, aux_effs[i]; is_aux=true, prefill_gain=0.55f0)
        off += D_MODEL_27B
    end
    return sp.has_steer || sp.has_aux
end

struct TieredKVSnap27B
    sink_k::Vector{Float16}
    sink_v::Vector{Float16}
    rec_k::Vector{Float16}
    rec_v::Vector{Float16}
    k_code::Vector{UInt32}
    k_sc::Vector{Float16}
    v_code::Vector{UInt32}
    v_sc::Vector{Float16}
    cat0_poles::Vector{Float16}
end

struct PrefixSnap27B
    pids::Vector{Int32}
    len::Int
    kv_poles_built::Int
    mkv_poles_built::Int
    kv_layers::Vector{TieredKVSnap27B}
    mkv_layer::TieredKVSnap27B
    dn_S::Vector{Vector{Float32}}
    dn_conv::Vector{Vector{Float32}}
    h_last::Vector{Float16}
end

function _snap_tkv_layer(ly::TieredKVLayer27B, n_tok::Int, n_blks::Int, max_seq::Int, max_blks::Int)::TieredKVSnap27B
    sk = Vector(ly.sink_k); sv = Vector(ly.sink_v)
    rk = Vector(ly.rec_k);  rv = Vector(ly.rec_v)
    kc = Vector{UInt32}(undef, N_KV_HEADS_27B * n_tok * 32)
    ks = Vector{Float16}(undef, N_KV_HEADS_27B * n_tok * 4)
    vc = Vector{UInt32}(undef, N_KV_HEADS_27B * n_tok * 32)
    vs = Vector{Float16}(undef, N_KV_HEADS_27B * n_tok * 4)
    if n_tok > 0
        @inbounds for h in 0:(N_KV_HEADS_27B - 1)
            copyto!(kc, h * n_tok * 32 + 1, ly.k_code, h * max_seq * 32 + 1, n_tok * 32)
            copyto!(vc, h * n_tok * 32 + 1, ly.v_code, h * max_seq * 32 + 1, n_tok * 32)
            copyto!(ks, h * n_tok * 4  + 1, ly.k_sc,   h * max_seq * 4  + 1, n_tok * 4)
            copyto!(vs, h * n_tok * 4  + 1, ly.v_sc,   h * max_seq * 4  + 1, n_tok * 4)
        end
    end
    cp = Vector{Float16}(undef, N_KV_HEADS_27B * n_blks * 384)
    if n_blks > 0
        @inbounds for h in 0:(N_KV_HEADS_27B - 1)
            copyto!(cp, h * n_blks * 384 + 1, ly.cat0_poles, h * max_blks * 384 + 1, n_blks * 384)
        end
    end
    return TieredKVSnap27B(sk, sv, rk, rv, kc, ks, vc, vs, cp)
end

function _restore_tkv_layer!(ly::TieredKVLayer27B, sn::TieredKVSnap27B, n_tok::Int, n_blks::Int, max_seq::Int, max_blks::Int)
    copyto!(ly.sink_k, sn.sink_k); copyto!(ly.sink_v, sn.sink_v)
    copyto!(ly.rec_k,  sn.rec_k);  copyto!(ly.rec_v,  sn.rec_v)
    if n_tok > 0
        @inbounds for h in 0:(N_KV_HEADS_27B - 1)
            copyto!(ly.k_code, h * max_seq * 32 + 1, sn.k_code, h * n_tok * 32 + 1, n_tok * 32)
            copyto!(ly.v_code, h * max_seq * 32 + 1, sn.v_code, h * n_tok * 32 + 1, n_tok * 32)
            copyto!(ly.k_sc,   h * max_seq * 4  + 1, sn.k_sc,   h * n_tok * 4  + 1, n_tok * 4)
            copyto!(ly.v_sc,   h * max_seq * 4  + 1, sn.v_sc,   h * n_tok * 4  + 1, n_tok * 4)
        end
    end
    if n_blks > 0
        @inbounds for h in 0:(N_KV_HEADS_27B - 1)
            copyto!(ly.cat0_poles, h * max_blks * 384 + 1, sn.cat0_poles, h * n_blks * 384 + 1, n_blks * 384)
        end
    end
end

function capture_prefix_snap_27b(meng::Cuckoo27BMtpEngine, kv::Cuckoo27BKVState, mkv::Cuckoo27BMtpKVState, pids::Vector{Int32}, len::Int)::PrefixSnap27B
    Metal.synchronize()
    @assert len >= 1
    lm = len - 1
    kv_lays = [_snap_tkv_layer(kv.kv_layers[i], len, kv.poles_built, kv.max_seq, kv.max_blks) for i in 1:16]
    mk_lay  = _snap_tkv_layer(mkv.kv, lm, mkv.poles_built, mkv.max_seq, mkv.max_blks)
    dn_s    = [Vector(kv.dn_S[i]) for i in 1:48]
    dn_c    = [Vector(kv.dn_conv[i]) for i in 1:48]
    h_l     = Vector(meng.mscr.h_last[1:D_MODEL_27B])
    return PrefixSnap27B(copy(pids[1:len]), len, kv.poles_built, mkv.poles_built, kv_lays, mk_lay, dn_s, dn_c, h_l)
end

function restore_prefix_snap_27b!(meng::Cuckoo27BMtpEngine, kv::Cuckoo27BKVState, mkv::Cuckoo27BMtpKVState, sn::PrefixSnap27B)
    L = sn.len
    @assert kv.max_seq >= L && mkv.max_seq >= L
    lm = L - 1
    @inbounds for i in 1:16
        _restore_tkv_layer!(kv.kv_layers[i], sn.kv_layers[i], L, sn.kv_poles_built, kv.max_seq, kv.max_blks)
    end
    _restore_tkv_layer!(mkv.kv, sn.mkv_layer, lm, sn.mkv_poles_built, mkv.max_seq, mkv.max_blks)
    @inbounds for i in 1:48
        copyto!(kv.dn_S[i], sn.dn_S[i])
        copyto!(kv.dn_conv[i], sn.dn_conv[i])
    end
    copyto!(meng.mscr.h_last, 1, sn.h_last, 1, D_MODEL_27B)
    kv.poles_built  = sn.kv_poles_built
    mkv.poles_built = sn.mkv_poles_built
    Metal.synchronize()
end

function _prefill_range_27b!(
    meng::Cuckoo27BMtpEngine, kv::Cuckoo27BKVState, mkv::Cuckoo27BMtpKVState,
    pids_sub::Vector{Int32}, start_pos::Int,
    bridge_h_prev::Union{Nothing,MtlVec{Float16}},
    chunk_size::Int, cat0_sparse::Bool, tail_guard::Int,
    do_argmax::Bool, emit_final_logits::Bool,
    steer::Union{Nothing,SteerSpec27B}, abort_fn,
)
    eng = meng.base; p = eng.pipes; s = eng.scratch; ms = meng.mscr
    mt_ptr = _sh_ptr(Int32, ms.mtp_tok_ids)
    Tp_sub = length(pids_sub)
    @assert Tp_sub >= 1

    # Bridge MTP token at `mtp_pos = start_pos - 1` pairing cached `h[start_pos]` with `pids_sub[1]`!
    if start_pos > 0 && bridge_h_prev !== nothing
        unsafe_store!(mt_ptr, pids_sub[1], 1)
        cb  = MTL.MTLCommandBuffer(eng.queue)
        enc = MTL.MTLComputeCommandEncoder(cb)
        bc, nb = 0, 0
        try
            bc, nb = _enc_mtp_prefill_kv_only!(
                meng, enc, kv, mkv,
                ms.mtp_tok_ids, bridge_h_prev, start_pos - 1, 1;
                cat0_sparse=cat0_sparse,
            )
        finally
            close(enc)
        end
        MTL.commit!(cb); MTL.wait_completed(cb)
        if bc > 0; mkv.poles_built = nb; end
    end

    return prefill_chunked!(
        eng, kv, pids_sub;
        chunk_size=chunk_size, cat0_sparse=cat0_sparse, tail_guard=tail_guard,
        start_pos=start_pos, return_logits=false, do_argmax=do_argmax,
        emit_final_logits=emit_final_logits, steer=steer, abort_fn=abort_fn,
        chunk_hook = function (enc, off, c0, Tc, is_last)
            n_ready = min(Tc, (Tp_sub - 1) - off)
            if n_ready > 0
                @inbounds for i in 1:n_ready
                    unsafe_store!(mt_ptr, pids_sub[off + i + 1], i)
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
end

function main()
    sph_path, mtp_path, init_seq = _parse_cli(ARGS)
    t_load0 = time()

    eng  = Cuckoo27BEngine(sph_path)
    meng = Cuckoo27BMtpEngine(eng, mtp_path)
    kv   = alloc_kv_state_27b(init_seq)
    mkv  = alloc_mtp_kv_state_27b(init_seq)
    sp   = alloc_steer_spec_27b()

    # One-time JIT warmup (both steered & neutral, greedy & stochastic, with callbacks) -> 0 ms JIT lag on Turn 1!
    t_warm0 = time()
    u_dummy = fill(Float32(1.0 / sqrt(Float64(D_MODEL_27B))), D_MODEL_27B)
    cb_noop = (new_ids::Vector{Int32}, total_gen::Int, v_steps::Int, dec_s::Float64) -> true
    ab_noop = () -> false
    clear_steer_spec!(sp)
    generate_mtp_ids_27b(
        meng, Int32[1, 2, 3, 4];
        draft_steps=2, max_new_tokens=4, st=kv, mst=mkv, steer=nothing,
        on_tokens=cb_noop, abort_fn=ab_noop,
    )
    set_steer_layer!(sp, 8, u_dummy, 0.5f0; is_aux=false, prefill_gain=1.0f0)
    set_steer_layer!(sp, 8, u_dummy, 0.3f0; is_aux=true,  prefill_gain=0.55f0)
    generate_mtp_ids_27b(
        meng, Int32[1, 2, 3, 4];
        draft_steps=2, max_new_tokens=4, st=kv, mst=mkv, steer=sp,
        on_tokens=cb_noop, abort_fn=ab_noop,
    )
    generate_mtp_ids_27b(
        meng, Int32[1, 2, 3, 4];
        draft_steps=2, max_new_tokens=4, temperature=0.35, top_p=0.90, top_k=20,
        presence_penalty=0.20, seed=42, st=kv, mst=mkv, steer=sp,
        on_tokens=cb_noop, abort_fn=ab_noop,
    )
    clear_steer_spec!(sp)
    warm_s = round(time() - t_warm0, digits=2)
    load_s = round(time() - t_load0, digits=2)

    pc_sys::Union{Nothing,PrefixSnap27B}    = nothing
    pc_latest::Union{Nothing,PrefixSnap27B} = nothing
    seen_tmp = Set{Int32}()
    rng_init = MersenneTwister(42)

    println(stdout, "[JULIA-WORKER-27B] Ready in $(load_s)s (warmup=$(warm_s)s, init_seq=$(init_seq))")
    flush(stdout)
    emit_proto(Dict(
        "type" => "ready",
        "load_sec" => load_s,
        "warmup_sec" => warm_s,
        "init_seq" => kv.max_seq,
    ))

    for raw_line in eachline(stdin)
        line = strip(raw_line)
        isempty(line) && continue
        local req
        try
            req = JSON.parse(line)
        catch e
            emit_proto(Dict("type" => "error", "error" => "JSON parse error: $(sprint(showerror, e))"))
            continue
        end

        cmd = String(get(req, "cmd", ""))
        if cmd == "ping"
            emit_proto(Dict("type" => "pong", "max_seq" => kv.max_seq))
        elseif cmd == "shutdown"
            emit_proto(Dict("type" => "bye"))
            break
        elseif cmd == "generate"
            try
                pids_any = get(req, "pids", Any[])
                pids = Int32[Int32(x) for x in pids_any]
                if isempty(pids)
                    emit_proto(Dict("type" => "error", "error" => "Empty pids"))
                    continue
                end
                max_total_gen    = max(1, Int(get(req, "max_total_gen", 1072)))
                draft_steps      = clamp(Int(get(req, "draft_steps", 2)), 1, 3)
                temperature      = Float64(get(req, "temperature", 0.0))
                top_p            = Float64(get(req, "top_p", 0.90))
                top_k            = Int(get(req, "top_k", 20))
                presence_penalty = Float64(get(req, "presence_penalty", 0.0))
                seed             = Int(get(req, "seed", 42))
                cat0_sparse      = Bool(get(req, "cat0_sparse", true))
                tail_guard       = Int(get(req, "tail_guard", 64))
                abort_file       = String(get(req, "abort_file", ""))
                steer_bin        = String(get(req, "steer_bin", ""))
                steer_meta       = get(req, "steer_meta", Dict{String,Any}())
                prefix_hint_len  = Int(get(req, "prefix_hint_len", 0))
                save_prefix_len  = Int(get(req, "save_prefix_len", 0))
                is_utility       = Bool(get(req, "is_utility", false))

                # Auto-expand KV cache if long conversation exceeds current capacity
                Tp = length(pids)
                req_seq = Tp + max_total_gen + 32
                if req_seq > kv.max_seq
                    new_cap = max(req_seq, min(262144, nextpow(2, req_seq)))
                    println(stdout, "[JULIA-WORKER-27B] Expanding KV cache: $(kv.max_seq) -> $(new_cap)")
                    flush(stdout)
                    kv  = nothing
                    mkv = nothing
                    GC.gc()
                    kv  = alloc_kv_state_27b(new_cap)
                    mkv = alloc_mtp_kv_state_27b(new_cap)
                end

                has_steer = _load_steer_into!(sp, steer_bin, steer_meta)
                active_sp = has_steer ? sp : nothing
                abort_fn  = isempty(abort_file) ? nothing : (() -> isfile(abort_file))

                on_tokens_cb = function (new_ids::Vector{Int32}, total_gen::Int, v_steps::Int, dec_s::Float64)
                    emit_proto(Dict(
                        "type" => "step",
                        "new_ids" => Int[Int(x) for x in new_ids],
                        "total_gen" => total_gen,
                        "verify_steps" => v_steps,
                        "decode_sec" => dec_s,
                    ))
                    return !(abort_fn !== nothing && abort_fn())
                end

                is_greedy = (temperature <= 1e-7 && presence_penalty == 0.0)
                use_pc = (active_sp === nothing && !is_utility && Tp > 1024)
                matched_snap::Union{Nothing,PrefixSnap27B} = nothing
                if use_pc
                    for cand in (pc_latest, pc_sys)
                        if cand !== nothing && cand.len < Tp && @view(pids[1:cand.len]) == cand.pids
                            if matched_snap === nothing || cand.len > matched_snap.len
                                matched_snap = cand
                            end
                        end
                    end
                    if matched_snap === nothing && (pc_latest !== nothing || pc_sys !== nothing)
                        ref_sn = pc_latest !== nothing ? pc_latest : pc_sys
                        lcp_i = 0
                        m_len = min(ref_sn.len, Tp)
                        @inbounds while lcp_i < m_len && ref_sn.pids[lcp_i + 1] == pids[lcp_i + 1]
                            lcp_i += 1
                        end
                        println(stdout, "[JULIA-PC-MISS] Tp=$(Tp) ref_len=$(ref_sn.len) lcp=$(lcp_i) hint=$(prefix_hint_len) save=$(save_prefix_len)")
                        flush(stdout)
                    end
                end

                t_p0 = time()
                start_pos = 0
                if matched_snap !== nothing
                    restore_prefix_snap_27b!(meng, kv, mkv, matched_snap)
                    start_pos = matched_snap.len
                else
                    reset_kv_state_27b!(kv)
                    reset_mtp_kv_state_27b!(mkv)
                end

                # Optional immutable system+tools checkpoint (`pc_sys`) for main session (`>= 1024` tok)
                if use_pc && start_pos < prefix_hint_len && prefix_hint_len < Tp && prefix_hint_len >= 1024
                    nxt_tmp, _ = _prefill_range_27b!(
                        meng, kv, mkv, pids[(start_pos + 1):prefix_hint_len], start_pos,
                        (start_pos > 0 ? meng.mscr.h_last : nothing),
                        256, cat0_sparse, tail_guard, false, false, active_sp, abort_fn,
                    )
                    if nxt_tmp < Int32(0) || (abort_fn !== nothing && abort_fn())
                        emit_proto(Dict("type" => "done", "gen_ids" => Int[], "prefill_tokens" => Tp, "prefill_s" => max(1e-6, time() - t_p0), "prefill_tok_s" => 0.0, "decode_tokens" => 0, "decode_s" => 0.0, "decode_tok_s" => 0.0, "hit_eos" => false, "aborted" => true, "verify_steps" => 0, "avg_toks_per_step" => 0.0, "mtp_accept_rate" => 0.0))
                        continue
                    end
                    pc_sys = capture_prefix_snap_27b(meng, kv, mkv, pids, prefix_hint_len)
                    start_pos = prefix_hint_len
                end

                # Save `pc_latest` right BEFORE trailing `<think>\n` so stripped-think next turns hit 100%!
                target_save = (use_pc && save_prefix_len >= 1024 && save_prefix_len < Tp) ? save_prefix_len : 0
                if use_pc && target_save > start_pos
                    nxt_tmp, _ = _prefill_range_27b!(
                        meng, kv, mkv, pids[(start_pos + 1):target_save], start_pos,
                        (start_pos > 0 ? meng.mscr.h_last : nothing),
                        256, cat0_sparse, tail_guard, false, false, active_sp, abort_fn,
                    )
                    if nxt_tmp < Int32(0) || (abort_fn !== nothing && abort_fn())
                        emit_proto(Dict("type" => "done", "gen_ids" => Int[], "prefill_tokens" => Tp, "prefill_s" => max(1e-6, time() - t_p0), "prefill_tok_s" => 0.0, "decode_tokens" => 0, "decode_s" => 0.0, "decode_tok_s" => 0.0, "hit_eos" => false, "aborted" => true, "verify_steps" => 0, "avg_toks_per_step" => 0.0, "mtp_accept_rate" => 0.0))
                        continue
                    end
                    pc_latest = capture_prefix_snap_27b(meng, kv, mkv, pids, target_save)
                    start_pos = target_save
                end

                nxt0, _ = _prefill_range_27b!(
                    meng, kv, mkv, pids[(start_pos + 1):Tp], start_pos,
                    (start_pos > 0 ? meng.mscr.h_last : nothing),
                    256, cat0_sparse, tail_guard, is_greedy, true, active_sp, abort_fn,
                )
                prefill_s = max(1e-6, time() - t_p0)
                if nxt0 < Int32(0) || (abort_fn !== nothing && abort_fn())
                    emit_proto(Dict("type" => "done", "gen_ids" => Int[], "prefill_tokens" => Tp, "prefill_s" => prefill_s, "prefill_tok_s" => (Tp - start_pos) / prefill_s, "decode_tokens" => 0, "decode_s" => 0.0, "decode_tok_s" => 0.0, "hit_eos" => false, "aborted" => true, "verify_steps" => 0, "avg_toks_per_step" => 0.0, "mtp_accept_rate" => 0.0, "prefix_cache_hit" => (matched_snap !== nothing), "prefix_cached_tokens" => (matched_snap !== nothing ? matched_snap.len : 0)))
                    continue
                end

                # Fallback save if `save_prefix_len` was not supplied
                if use_pc && target_save == 0 && (pc_latest === nothing || pc_latest.len != Tp)
                    pc_latest = capture_prefix_snap_27b(meng, kv, mkv, pids, Tp)
                end

                lg_ptr = _sh_ptr(Float32, meng.base.scratch.logits)
                empty!(seen_tmp)
                rng_first = MersenneTwister(seed)
                tok_cur = if is_greedy
                    nxt0
                else
                    tc, _, _, _ = _sample_topk_probs_27b(lg_ptr, 0, temperature, top_p, top_k, presence_penalty, seen_tmp, rng_first; need_dict=false)
                    tc
                end

                res = generate_mtp_ids_27b(
                    meng, Int32[];
                    draft_steps=draft_steps,
                    max_new_tokens=max_total_gen,
                    chunk_size=256,
                    cat0_sparse=cat0_sparse,
                    ignore_eos=false,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    presence_penalty=presence_penalty,
                    seed=seed + 1,
                    tail_guard=tail_guard,
                    commit_on_exit=false,
                    st=kv,
                    mst=mkv,
                    skip_prefill=true,
                    initial_tok=tok_cur,
                    initial_pos=Tp,
                    steer=active_sp,
                    on_tokens=on_tokens_cb,
                    abort_fn=abort_fn,
                )

                emit_proto(Dict(
                    "type" => "done",
                    "gen_ids" => Int[Int(x) for x in res.gen_ids],
                    "prefill_tokens" => Tp,
                    "prefill_s" => prefill_s,
                    "prefill_tok_s" => (Tp - start_pos) / prefill_s,
                    "prefix_cache_hit" => (matched_snap !== nothing),
                    "prefix_cached_tokens" => (matched_snap !== nothing ? matched_snap.len : 0),
                    "decode_tokens" => res.decode_tokens,
                    "decode_s" => res.decode_s,
                    "decode_tok_s" => res.decode_tok_s,
                    "hit_eos" => res.hit_eos,
                    "aborted" => res.aborted,
                    "verify_steps" => res.verify_steps,
                    "avg_toks_per_step" => res.avg_toks_per_step,
                    "mtp_accept_rate" => res.mtp_accept_rate,
                ))
            catch e
                bt = sprint(showerror, e, catch_backtrace())
                println(stderr, "[JULIA-WORKER-27B] Error during generate:\n", bt)
                flush(stderr)
                emit_proto(Dict("type" => "error", "error" => sprint(showerror, e)))
            end
        else
            emit_proto(Dict("type" => "error", "error" => "Unknown cmd: $cmd"))
        end
    end
end

main()
