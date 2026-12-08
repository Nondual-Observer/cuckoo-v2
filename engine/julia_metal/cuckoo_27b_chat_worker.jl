#!/usr/bin/env julia
# cuckoo_27b_chat_worker.jl
# ==============================================================================
# Persistent Pure Julia + Apple Metal NDJSON Streaming Worker.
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

                # Auto-expand KV cache if long conversation exceeds current capacity
                req_seq = length(pids) + max_total_gen + 32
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

                res = generate_mtp_ids_27b(
                    meng, pids;
                    draft_steps=draft_steps,
                    max_new_tokens=max_total_gen,
                    chunk_size=256,
                    cat0_sparse=cat0_sparse,
                    ignore_eos=false,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    presence_penalty=presence_penalty,
                    seed=seed,
                    tail_guard=tail_guard,
                    commit_on_exit=false,
                    st=kv,
                    mst=mkv,
                    steer=active_sp,
                    on_tokens=on_tokens_cb,
                    abort_fn=abort_fn,
                )

                emit_proto(Dict(
                    "type" => "done",
                    "gen_ids" => Int[Int(x) for x in res.gen_ids],
                    "prefill_tokens" => res.prefill_tokens,
                    "prefill_s" => res.prefill_s,
                    "prefill_tok_s" => res.prefill_tok_s,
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
