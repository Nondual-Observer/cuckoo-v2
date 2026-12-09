# cuckoo_27b_sph_loader.jl
# ==============================================================================
# Direct Zero-Python `.sph` v3.5 Mixed-Sphere (`u4 S63_FP16` + `i8 S255_FP16`)
# Loader for `Qwen3.8-27B Cuckoo v2` (`14.79 GiB`) + `MTP v35 i8` (`0.41 GiB`)
# in Julia + `Metal.jl` (zero Python).
#
# Supports:
#   - Concrete `MtlVec{T} = MtlVector{T, Metal.PrivateStorage}` (0 dynamic dispatch)
#   - Mixed `u4 + i8` row-split projections (`L0.wqkv + L0.wz`, `L7.wq + L7.wk/wv`)
#     with zero-copy `col_off` output offsets (`0` concatenate kernels!)
#   - Zero-copy `w_kv_byte_off` / `sc_kv_byte_off` slice on `mtp.w_qkv` for
#     `M103` `KV-only` MTP prefill (`0` extra weight bytes!)
# ==============================================================================

using JSON
using Metal

const SPH3_MAGIC_27B  = Vector{UInt8}(codeunits("SPH3V30\0"))
const FULL_SET_27B    = Set([3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63])

const N_LAYERS_27B     = 64
const D_MODEL_27B      = 5120
const D_FFN_27B        = 17408
const VOCAB_SIZE_27B   = 248320
const N_ATTN_HEADS_27B = 24
const N_KV_HEADS_27B   = 4
const GQA_27B          = 6
const ATTN_HD_27B      = 256
const FULL_O_DIM_27B   = 6144
const ROTARY_DIM_27B   = 64
const ROPE_BASE_27B    = 10_000_000.0
const DN_KEY_HEADS_27B = 16
const DN_VAL_HEADS_27B = 48
const DN_HD_27B        = 128
const DN_QKV_DIM_27B   = 10240
const DN_O_DIM_27B     = 6144
const THINK_CLOSE_27B  = Int32(248069)
const STOP_ID_1_27B    = Int32(248044)
const STOP_ID_2_27B    = Int32(248046)

const MtlVec{T}   = MtlVector{T, Metal.PrivateStorage}
const MtlShVec{T} = MtlVector{T, Metal.SharedStorage}

struct Swz8Part27B
    is_i8::Bool
    w_swz::MtlVec{UInt32}
    g_swz::MtlVec{Float16}
    n_rblk::UInt32
    r_orig::UInt32
    n_kg::UInt32
    col_off::Int  # element offset along output row (multiple of 8)
end

struct Swz8Matrix27B
    r_total::UInt32
    n_kg::UInt32
    parts::Vector{Swz8Part27B}
end

struct Swz32WDown27B
    is_i8::Bool
    w_swz32::MtlVec{UInt32}
    g_swz32::MtlVec{Float16}
end

struct RawS63Embed27B
    w_u32::MtlVec{UInt32}   # [VOCAB * 640]
    sc_f16::MtlVec{Float16} # [VOCAB * 80]
end

struct FullAttnLayerWeights27B
    in_ln::MtlVec{Float32}
    po_ln::MtlVec{Float32}
    qn::MtlVec{Float32}
    kn::MtlVec{Float32}
    w_qkv::Swz8Matrix27B
    wo::Swz8Matrix27B
    w_gu::Swz8Matrix27B
    wd::Swz32WDown27B
end

struct GdnLayerWeights27B
    in_ln::MtlVec{Float32}
    po_ln::MtlVec{Float32}
    w_qkvz::Swz8Matrix27B
    w_ab::MtlVec{Float32}   # [96 * 5120] row-major
    wout::Swz8Matrix27B
    cw::MtlVec{Float32}     # [10240 * 4] FP32!
    neg_exp_A::MtlVec{Float32}
    dt_b::MtlVec{Float32}
    la_n::MtlVec{Float32}
    w_gu::Swz8Matrix27B
    wd::Swz32WDown27B
end

struct Cuckoo27BWeights
    lut16::Vector{Float32}
    embed::RawS63Embed27B
    lm_head::Swz8Matrix27B
    final_ln::MtlVec{Float32}
    is_full::Vector{Bool}
    full_layers::Vector{FullAttnLayerWeights27B}
    gdn_layers::Vector{GdnLayerWeights27B}
    layer_subidx::Vector{Int}
    resident_bytes::Int64
end

struct Cuckoo27BMtpWeights
    rope_offset::Int
    emb_first::Bool
    pre_emb_ln::MtlVec{Float32}
    pre_hid_ln::MtlVec{Float32}
    in_ln::MtlVec{Float32}
    po_ln::MtlVec{Float32}
    qn::MtlVec{Float32}
    kn::MtlVec{Float32}
    norm::MtlVec{Float32}
    fc::Swz8Matrix27B
    w_qkv::Swz8Matrix27B
    w_kv_w_off::Int       # byte offset into `w_qkv.parts[end].w_swz` for `[wk, wv]` (`2048` rows)
    w_kv_g_off::Int       # byte offset into `w_qkv.parts[end].g_swz` for `[wk, wv]` (`2048` rows)
    w_kv_is_i8::Bool
    wo::Swz8Matrix27B
    w_gu::Swz8Matrix27B
    wd::Swz32WDown27B
end

function _read_raw_f32_27b(io::IO, data_base::Int64, e::AbstractDict)::Vector{Float32}
    seek(io, data_base + Int64(e["offset"]))
    nb  = Int64(e["nbytes"])
    fmt = lowercase(String(get(e, "fmt", get(e, "dtype", "raw_fp32"))))
    if fmt in ("raw_fp32", "float32")
        buf = Vector{Float32}(undef, nb ÷ 4)
        read!(io, buf)
        return buf
    elseif fmt in ("raw_fp16", "float16")
        buf16 = Vector{Float16}(undef, nb ÷ 2)
        read!(io, buf16)
        return Float32.(buf16)
    else
        u16 = Vector{UInt16}(undef, nb ÷ 2)
        read!(io, u16)
        return reinterpret(Float32, UInt32.(u16) .<< 16)
    end
end

function _read_q_raw_27b(io::IO, data_base::Int64, e::AbstractDict)
    R_s = Int(e["stored_shape"][1])
    C_s = Int(e["stored_shape"][2])
    sg  = Int(e["scale_group"])
    fmt = String(e["fmt"])
    @assert sg == 64 "Expected scale_group=64, got $sg"
    is_i8 = (fmt == "sph3_i8_fp16")
    @assert is_i8 || fmt == "sph3_u4_fp16" "Unsupported quant fmt=$fmt"

    seek(io, data_base + Int64(e["off_w"]))
    n_u32 = is_i8 ? (R_s * (C_s ÷ 4)) : (R_s * (C_s ÷ 8))
    w = Vector{UInt32}(undef, n_u32)
    read!(io, w)

    seek(io, data_base + Int64(e["off_sc"]))
    sc = Vector{Float16}(undef, R_s * (C_s ÷ 64))
    read!(io, sc)
    return w, sc, R_s, C_s, is_i8
end

function _pack_swz8_part_27b(io::IO, data_base::Int64, toc::AbstractDict, names::Vector{String}, col_off::Int, expected_k::Int)::Swz8Part27B
    parts_w  = Vector{Vector{UInt32}}()
    parts_sc = Vector{Vector{Float16}}()
    R_tot = 0
    C_dim = 0
    is_i8_ref = false
    for (idx, nm) in enumerate(names)
        w, sc, rs, cs, is_i8 = _read_q_raw_27b(io, data_base, toc[nm])
        if idx == 1
            is_i8_ref = is_i8
        else
            @assert is_i8 == is_i8_ref "Mismatched fmt inside homogeneous group $names"
        end
        push!(parts_w, w)
        push!(parts_sc, sc)
        R_tot += rs
        C_dim = cs
    end
    w_cat  = length(parts_w) == 1  ? parts_w[1]  : vcat(parts_w...)
    sc_cat = length(parts_sc) == 1 ? parts_sc[1] : vcat(parts_sc...)
    @assert C_dim == expected_k "Expected K=$expected_k, got $C_dim for $names"
    @assert R_tot % 8 == 0 "Expected R multiple of 8, got $R_tot for $names"
    n_kg   = C_dim ÷ 64
    n_rblk = R_tot ÷ 8
    u32_per_kg = is_i8_ref ? 16 : 8  # 64 int8 = 16 uint32; 64 u4 = 8 uint32!

    # Note: Julia column-major `w_cat` read from C row-major `[R_tot, n_kg, u32_per_kg]`
    # has fast-to-slow axes `(u32_per_kg, n_kg, 8, n_rblk)`.
    # Permuting `(1, 3, 2, 4)` gives C row-major `[n_rblk, n_kg, 8, u32_per_kg]`!
    W4    = reshape(w_cat, u32_per_kg, n_kg, 8, n_rblk)
    w_swz = vec(permutedims(W4, (1, 3, 2, 4)))
    S3    = reshape(sc_cat, n_kg, 8, n_rblk)
    g_swz = vec(permutedims(S3, (2, 1, 3)))

    return Swz8Part27B(is_i8_ref, MtlVector(w_swz), MtlVector(g_swz), UInt32(n_rblk), UInt32(R_tot), UInt32(n_kg), col_off)
end

function _pack_swz8_27b(io::IO, data_base::Int64, toc::AbstractDict, names::Vector{String}; expected_k::Int=D_MODEL_27B)::Swz8Matrix27B
    groups = Vector{Vector{String}}()
    fmts   = Vector{String}()
    for nm in names
        f = String(toc[nm]["fmt"])
        if !isempty(groups) && fmts[end] == f
            push!(groups[end], nm)
        else
            push!(groups, [nm])
            push!(fmts, f)
        end
    end

    parts   = Vector{Swz8Part27B}(undef, length(groups))
    col_off = 0
    for (gi, g_names) in enumerate(groups)
        @assert col_off % 8 == 0 "Row-split col_off=$col_off must be multiple of 8"
        p = _pack_swz8_part_27b(io, data_base, toc, g_names, col_off, expected_k)
        parts[gi] = p
        col_off += Int(p.r_orig)
    end
    return Swz8Matrix27B(UInt32(col_off), UInt32(expected_k ÷ 64), parts)
end

function _pack_swz32_wd_27b(io::IO, data_base::Int64, toc::AbstractDict, name::String)::Swz32WDown27B
    w_cat, sc_cat, R_s, C_s, is_i8 = _read_q_raw_27b(io, data_base, toc[name])
    @assert R_s == D_FFN_27B && C_s == D_MODEL_27B "Unexpected W_down stored_shape ($R_s, $C_s) for $name"
    n_cb = D_MODEL_27B ÷ 64 # 80
    n_kt = D_FFN_27B ÷ 32   # 544
    u32_per_cb = is_i8 ? 16 : 8  # 64 int8 = 16 uint32; 64 u4 = 8 uint32!

    W4      = reshape(w_cat, u32_per_cb, n_cb, 32, n_kt)
    w_swz32 = vec(permutedims(W4, (1, 3, 4, 2)))
    S2      = reshape(sc_cat, n_cb, D_FFN_27B)
    g_swz32 = vec(permutedims(S2, (2, 1)))

    return Swz32WDown27B(is_i8, MtlVector(w_swz32), MtlVector(g_swz32))
end

function _open_sph3_header_27b(io::IO)
    magic = read(io, 8)
    @assert magic == SPH3_MAGIC_27B "Unsupported .sph magic: $(String(magic))"
    ver     = read(io, UInt32)
    hdr_len = read(io, UInt32)
    @assert ver == 3 "Expected SPH3V30 v3, got $ver"
    hdr = JSON.parse(String(read(io, hdr_len)))
    toc = Dict{String,Any}()
    for entry in hdr["toc"]
        toc[String(entry["name"])] = entry
    end
    return hdr, toc, Int64(16 + hdr_len)
end

function load_cuckoo_27b_sph(sph_path::AbstractString)::Cuckoo27BWeights
    t0 = time()
    open(sph_path, "r") do io
        hdr, toc, data_base = _open_sph3_header_27b(io)
        lut16 = Float32[Float32(x) for x in hdr["lut16"]]

        println("[JULIA-METAL-27B] Loading $(basename(sph_path)) ($(round(filesize(sph_path)/1024^3, digits=3)) GiB) directly into Metal swz8/swz32...")
        flush(stdout)

        ew, esc, _, _, emb_i8 = _read_q_raw_27b(io, data_base, toc["embed_tokens"])
        @assert !emb_i8 "embed_tokens expected in u4 S63_FP16"
        embed    = RawS63Embed27B(MtlVector(ew), MtlVector(esc))
        ew = nothing; esc = nothing; GC.gc()

        lm_head  = _pack_swz8_27b(io, data_base, toc, ["lm_head"]; expected_k=D_MODEL_27B)
        final_ln = MtlVector(_read_raw_f32_27b(io, data_base, toc["final_ln"]))
        GC.gc()

        is_full      = Bool[]
        full_layers  = FullAttnLayerWeights27B[]
        gdn_layers   = GdnLayerWeights27B[]
        layer_subidx = Int[]

        for l in 0:(N_LAYERS_27B - 1)
            isf = (l in FULL_SET_27B)
            push!(is_full, isf)
            in_ln = MtlVector(_read_raw_f32_27b(io, data_base, toc["L$(l).in_ln"]))
            po_ln = MtlVector(_read_raw_f32_27b(io, data_base, toc["L$(l).po_ln"]))
            w_gu  = _pack_swz8_27b(io, data_base, toc, ["L$(l).wg", "L$(l).wu"]; expected_k=D_MODEL_27B)
            wd    = _pack_swz32_wd_27b(io, data_base, toc, "L$(l).wd")
            if isf
                qn    = MtlVector(_read_raw_f32_27b(io, data_base, toc["L$(l).qn"]))
                kn    = MtlVector(_read_raw_f32_27b(io, data_base, toc["L$(l).kn"]))
                w_qkv = _pack_swz8_27b(io, data_base, toc, ["L$(l).wq", "L$(l).wk", "L$(l).wv"]; expected_k=D_MODEL_27B)
                wo    = _pack_swz8_27b(io, data_base, toc, ["L$(l).wo"]; expected_k=FULL_O_DIM_27B)
                push!(full_layers, FullAttnLayerWeights27B(in_ln, po_ln, qn, kn, w_qkv, wo, w_gu, wd))
                push!(layer_subidx, length(full_layers))
            else
                w_qkvz    = _pack_swz8_27b(io, data_base, toc, ["L$(l).wqkv", "L$(l).wz"]; expected_k=D_MODEL_27B)
                wa        = _read_raw_f32_27b(io, data_base, toc["L$(l).wa"])
                wb        = _read_raw_f32_27b(io, data_base, toc["L$(l).wb"])
                w_ab      = MtlVector(vcat(wa, wb))
                wout      = _pack_swz8_27b(io, data_base, toc, ["L$(l).wout"]; expected_k=DN_O_DIM_27B)
                cw_key    = haskey(toc, "L$(l).conv_w")  ? "L$(l).conv_w"  : "L$(l).cw"
                dt_key    = haskey(toc, "L$(l).dt_bias") ? "L$(l).dt_bias" : "L$(l).dt_b"
                cw        = MtlVector(_read_raw_f32_27b(io, data_base, toc[cw_key]))
                a_log     = _read_raw_f32_27b(io, data_base, toc["L$(l).A_log"])
                neg_exp_A = MtlVector(Float32.(-exp.(a_log)))
                dt_b      = MtlVector(_read_raw_f32_27b(io, data_base, toc[dt_key]))
                la_n      = MtlVector(_read_raw_f32_27b(io, data_base, toc["L$(l).la_n"]))
                push!(gdn_layers, GdnLayerWeights27B(in_ln, po_ln, w_qkvz, w_ab, wout, cw, neg_exp_A, dt_b, la_n, w_gu, wd))
                push!(layer_subidx, length(gdn_layers))
            end
            if (l + 1) % 8 == 0
                GC.gc()
                println("  [LOAD] L$(lpad(l + 1, 2))/64 ($(round(time()-t0, digits=1))s, Metal=$(round(Metal.current_device().currentAllocatedSize/1024^3, digits=2)) GiB)")
                flush(stdout)
            end
        end

        GC.gc(true)
        res_b = Int64(Metal.current_device().currentAllocatedSize)
        println("[JULIA-METAL-27B] Loaded all 64 layers in $(round(time()-t0, digits=2))s | Metal Allocated = $(round(res_b/1024^3, digits=3)) GiB")
        flush(stdout)
        return Cuckoo27BWeights(lut16, embed, lm_head, final_ln, is_full, full_layers, gdn_layers, layer_subidx, res_b)
    end
end

function load_cuckoo_27b_mtp_sph(mtp_sph_path::AbstractString, main_lut16::Vector{Float32})::Cuckoo27BMtpWeights
    t0 = time()
    open(mtp_sph_path, "r") do io
        hdr, toc, data_base = _open_sph3_header_27b(io)
        mtp_lut = Float32[Float32(x) for x in hdr["lut16"]]
        @assert maximum(abs.(mtp_lut .- main_lut16)) < 1e-5 "MTP lut16 differs from main lut16!"

        rope_off  = Int(get(hdr, "rope_offset", 0))
        emb_first = Bool(get(hdr, "emb_first", true))

        w_qkv = _pack_swz8_27b(io, data_base, toc, ["mtp.wq", "mtp.wk", "mtp.wv"]; expected_k=D_MODEL_27B)
        # Compute exact byte offset of `[mtp.wk, mtp.wv]` (`rows 12288..14335`, `n_rblk = 256`) inside `w_qkv`!
        kp = w_qkv.parts[end]
        r_skip = 12288 - kp.col_off
        @assert r_skip >= 0 && r_skip % 8 == 0 && (kp.col_off + Int(kp.r_orig) == 14336) "MTP [wk, wv] (rows 12288..14335) must reside contiguously in w_qkv.parts[end]"
        rblk_skip = r_skip ÷ 8
        n_kg = Int(kp.n_kg) # 80
        u32_per_rblk = kp.is_i8 ? (n_kg * 8 * 16) : (n_kg * 8 * 8)
        w_kv_w_off = rblk_skip * u32_per_rblk * sizeof(UInt32)
        w_kv_g_off = rblk_skip * (n_kg * 8) * sizeof(Float16)

        w = Cuckoo27BMtpWeights(
            rope_off,
            emb_first,
            MtlVector(_read_raw_f32_27b(io, data_base, toc["mtp.pre_fc_norm_embedding"])),
            MtlVector(_read_raw_f32_27b(io, data_base, toc["mtp.pre_fc_norm_hidden"])),
            MtlVector(_read_raw_f32_27b(io, data_base, toc["mtp.in_ln"])),
            MtlVector(_read_raw_f32_27b(io, data_base, toc["mtp.po_ln"])),
            MtlVector(_read_raw_f32_27b(io, data_base, toc["mtp.qn"])),
            MtlVector(_read_raw_f32_27b(io, data_base, toc["mtp.kn"])),
            MtlVector(_read_raw_f32_27b(io, data_base, toc["mtp.norm"])),
            _pack_swz8_27b(io, data_base, toc, ["mtp.fc"]; expected_k=2 * D_MODEL_27B),
            w_qkv,
            w_kv_w_off,
            w_kv_g_off,
            kp.is_i8,
            _pack_swz8_27b(io, data_base, toc, ["mtp.wo"]; expected_k=FULL_O_DIM_27B),
            _pack_swz8_27b(io, data_base, toc, ["mtp.wg", "mtp.wu"]; expected_k=D_MODEL_27B),
            _pack_swz32_wd_27b(io, data_base, toc, "mtp.wd"),
        )
        GC.gc(true)
        res_b = Int64(Metal.current_device().currentAllocatedSize)
        println("[JULIA-METAL-27B] Attached MTP sidecar $(basename(mtp_sph_path)) in $(round((time()-t0)*1000, digits=1)) ms | Total Metal = $(round(res_b/1024^3, digits=3)) GiB")
        flush(stdout)
        return w
    end
end
