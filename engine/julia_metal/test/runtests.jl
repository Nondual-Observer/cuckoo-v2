#!/usr/bin/env julia
# ==============================================================================
# Standalone Weight-Free Metal GPU Kernel Unit Tests for Cuckoo v2
# ==============================================================================
# Verifies compilation and numerical accuracy against Float64/Float32 CPU
# reference computations using small synthetic MtlArray buffers (0 .sph weights,
# 0 Python runtime dependencies).
#
# Run from the repository root:
#   julia --project=engine/julia_metal engine/julia_metal/test/runtests.jl
# ==============================================================================

using Test
using Metal
using Random
using Statistics
using Printf

const KERNELS_JL = normpath(joinpath(@__DIR__, "..", "cuckoo_27b_metal_kernels.jl"))
include(KERNELS_JL)

const LUT16_REF = Float32[
    -1.00000, -0.76462, -0.60124, -0.46844, -0.35224, -0.24589, -0.14543, -0.04814,
    +0.04814, +0.14543, +0.24589, +0.35224, +0.46844, +0.60124, +0.76462, +1.00000,
]

# ------------------------------------------------------------------------------
# Dispatch and CPU Reference Helpers
# ------------------------------------------------------------------------------
@inline function _dispatch_sync!(queue::MTL.MTLCommandQueueInstance, fn::Function)
    cb = MTL.MTLCommandBuffer(queue)
    enc = MTL.MTLComputeCommandEncoder(cb)
    try
        fn(enc)
    finally
        MTL.close(enc)
    end
    MTL.commit!(cb)
    MTL.wait_completed(cb)
end

@inline function _set_u32!(enc::MTL.MTLComputeCommandEncoderInstance, u::Vector{UInt32}, n::Int, idx::Int)
    GC.@preserve u set_bytes_ptr!(enc, pointer(u), n, idx)
end

function fwht_pow2_cpu(x::AbstractVector{<:Real})
    n = length(x)
    y = Float64.(x)
    st = 1
    while st < n
        step = st << 1
        @inbounds for i in 1:step:n
            for j in 0:(st - 1)
                a = y[i + j]
                b = y[i + j + st]
                y[i + j] = a + b
                y[i + j + st] = a - b
            end
        end
        st = step
    end
    return y ./ sqrt(Float64(n))
end

function paley2_h12_matrix()
    flat = _paley2_h12()
    H = Matrix{Float64}(undef, 12, 12)
    for r in 1:12, c in 1:12
        H[r, c] = Float64(flat[(r - 1) * 12 + c])
    end
    return H
end

const H12_REF = paley2_h12_matrix()
const SK192_REF = _det_rademacher_256(UInt64(20261202))[1:192]
const SV256_REF = _det_rademacher_256(UInt64(20261203))

function r256_cpu(x::AbstractVector{<:Real})
    s = Float64.(SV256_REF)
    return fwht_pow2_cpu(Float64.(x) .* s) .* s
end

function rk_h64_paley192_cpu(x::AbstractVector{<:Real})
    @assert length(x) == 256
    out = Vector{Float64}(undef, 256)
    out[1:64] .= fwht_pow2_cpu(x[1:64])
    # NoPE-192: D_s * (H_12 kron H_16 / sqrt(192)) * D_s
    y = Float64.(x[65:256]) .* Float64.(SK192_REF)
    Y = reshape(y, 16, 12)
    for b in 1:12
        Y[:, b] .= fwht_pow2_cpu(@view(Y[:, b])) .* 4.0 # unnormalized H_16
    end
    Z = Y * transpose(H12_REF)
    out[65:256] .= (vec(Z) ./ sqrt(192.0)) .* Float64.(SK192_REF)
    return out
end

function rms_norm_f16_vec(x::AbstractVector{Float16}, w::AbstractVector{Float32}; quant_f16::Bool=true)
    xf = Float64.(x)
    inv_rms = 1.0 / sqrt(mean(xf .* xf) + 1e-6)
    y = xf .* inv_rms .* Float64.(w)
    return quant_f16 ? Float64.(Float16.(y)) : y
end

function build_rope_cos_sin(max_seq::Int)
    inv_freq = Float64[1.0 / (10_000_000.0 ^ (Float64(2 * i) / 64.0)) for i in 0:31]
    cos_v = Vector{Float32}(undef, max_seq * 64)
    sin_v = Vector{Float32}(undef, max_seq * 64)
    for pos in 0:(max_seq - 1), i in 0:31
        ang = Float64(pos) * inv_freq[i + 1]
        c = Float32(cos(ang))
        s = Float32(sin(ang))
        base = pos * 64
        cos_v[base + i + 1] = c
        cos_v[base + 32 + i + 1] = c
        sin_v[base + i + 1] = s
        sin_v[base + 32 + i + 1] = s
    end
    return cos_v, sin_v
end

function pack_swz8_u4_cpu(W_idx::Matrix{Int}, G::Matrix{Float16})
    R, K = size(W_idx)
    @assert R % 8 == 0 && K % 64 == 0
    n_rblk = R ÷ 8
    n_kg = K ÷ 64
    w_raw = Vector{UInt32}(undef, 8 * n_kg * R)
    p = 1
    @inbounds for r in 1:R, kg in 1:n_kg, u in 1:8
        word = UInt32(0)
        k0 = (kg - 1) * 64 + (u - 1) * 8
        for j in 1:8
            word |= UInt32(W_idx[r, k0 + j] & 0x0f) << (4 * (j - 1))
        end
        w_raw[p] = word
        p += 1
    end
    W4 = reshape(w_raw, 8, n_kg, 8, n_rblk)
    w_swz = vec(permutedims(W4, (1, 3, 2, 4)))
    sc_raw = Vector{Float16}(undef, n_kg * R)
    ps = 1
    @inbounds for r in 1:R, kg in 1:n_kg
        sc_raw[ps] = G[r, kg]
        ps += 1
    end
    S3 = reshape(sc_raw, n_kg, 8, n_rblk)
    g_swz = vec(permutedims(S3, (2, 1, 3)))
    return w_swz, g_swz
end

function pack_swz8_i8_cpu(W_i8::Matrix{Int8}, G::Matrix{Float16})
    R, K = size(W_i8)
    @assert R % 8 == 0 && K % 64 == 0
    n_rblk = R ÷ 8
    n_kg = K ÷ 64
    w_raw = Vector{UInt32}(undef, 16 * n_kg * R)
    p = 1
    @inbounds for r in 1:R, kg in 1:n_kg, u in 1:16
        k0 = (kg - 1) * 64 + (u - 1) * 4
        b0 = UInt32(reinterpret(UInt8, W_i8[r, k0 + 1]))
        b1 = UInt32(reinterpret(UInt8, W_i8[r, k0 + 2]))
        b2 = UInt32(reinterpret(UInt8, W_i8[r, k0 + 3]))
        b3 = UInt32(reinterpret(UInt8, W_i8[r, k0 + 4]))
        w_raw[p] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        p += 1
    end
    W4 = reshape(w_raw, 16, n_kg, 8, n_rblk)
    w_swz = vec(permutedims(W4, (1, 3, 2, 4)))
    sc_raw = Vector{Float16}(undef, n_kg * R)
    ps = 1
    @inbounds for r in 1:R, kg in 1:n_kg
        sc_raw[ps] = G[r, kg]
        ps += 1
    end
    S3 = reshape(sc_raw, n_kg, 8, n_rblk)
    g_swz = vec(permutedims(S3, (2, 1, 3)))
    return w_swz, g_swz
end

function pack_swz32_u4_cpu(W_idx::Matrix{Int}, G::Matrix{Float16})
    R_s, C_s = size(W_idx) # (17408, 5120)
    @assert R_s == 17408 && C_s == 5120
    n_cb = 80
    n_kt = 544
    w_raw = Vector{UInt32}(undef, 8 * n_cb * R_s)
    p = 1
    @inbounds for r in 1:R_s, cb in 1:n_cb, u in 1:8
        word = UInt32(0)
        c0 = (cb - 1) * 64 + (u - 1) * 8
        for j in 1:8
            word |= UInt32(W_idx[r, c0 + j] & 0x0f) << (4 * (j - 1))
        end
        w_raw[p] = word
        p += 1
    end
    W4 = reshape(w_raw, 8, n_cb, 32, n_kt)
    w_swz32 = vec(permutedims(W4, (1, 3, 4, 2)))
    sc_raw = Vector{Float16}(undef, n_cb * R_s)
    ps = 1
    @inbounds for r in 1:R_s, cb in 1:n_cb
        sc_raw[ps] = G[r, cb]
        ps += 1
    end
    S2 = reshape(sc_raw, n_cb, R_s)
    g_swz32 = vec(permutedims(S2, (2, 1)))
    return w_swz32, g_swz32
end

function dequant_s63_tok(codes::AbstractVector{UInt32}, sc::AbstractVector{Float16}, lut::Vector{Float32})
    @assert length(codes) == 32 && length(sc) == 4
    out = Vector{Float64}(undef, 256)
    @inbounds for lane in 0:31
        w = codes[lane + 1]
        s = Float64(sc[(lane >> 3) + 1])
        base = lane * 8
        for j in 0:7
            idx = Int((w >> (4 * j)) & 0x0f) + 1
            out[base + j + 1] = Float64(Float16(Float64(lut[idx]) * s))
        end
    end
    return out
end

function record_result!(results::Vector{Tuple{String, Float64, Float64}}, name::String, err::Float64, dt_ms::Float64)
    push!(results, (name, err, dt_ms))
    @printf("  [PASS] %-34s | max_abs_err = %.3e | %.2f ms\n", name, err, dt_ms)
end

# ------------------------------------------------------------------------------
# Test Suite
# ------------------------------------------------------------------------------
function run_all_tests()
    t_suite = time()
    rng = MersenneTwister(20261209)
    dev = Metal.device()
    queue = Metal.global_queue(dev)
    results = Tuple{String, Float64, Float64}[]

    println("[METAL-UNIT-TEST] Device: $(dev.name)")

    @testset "Cuckoo v2 MSL Metal Kernels (Weight-Free)" begin
        # ----------------------------------------------------------------------
        # 1. Pipeline Compilation (all 57 MSL kernels)
        # ----------------------------------------------------------------------
        t0 = time()
        pipes = compile_cuckoo_27b_pipelines(dev, LUT16_REF)
        t_comp = (time() - t0) * 1000.0
        @testset "1. Compile all 57 MSL pipelines" begin
            fnames = fieldnames(Cuckoo27BMetalPipelines)
            @test length(fnames) == 58 # lib + 57 PSOs
            n_pso = 0
            for f in fnames[2:end]
                pso = getfield(pipes, f)
                @test pso isa MTL.MTLComputePipelineStateInstance
                @test _objc_ptr(pso) != C_NULL
                n_pso += 1
            end
            @test n_pso == 57
            record_result!(results, "compile_57_pipelines", 0.0, t_comp)
        end

        # ----------------------------------------------------------------------
        # 2. Norms & Rotations
        # ----------------------------------------------------------------------
        @testset "2. Norms & Rotations" begin
            M = 3
            D = 5120
            h_host = Float16.(0.5 .* randn(rng, Float32, M * D))
            w_host = Float32.(0.8 .+ 0.4 .* rand(rng, Float32, D))
            h_gpu = MtlVector(h_host)
            w_gpu = MtlVector(w_host)
            xr_gpu = Metal.zeros(Float16, M * D)
            x32_gpu = Metal.zeros(Float32, M * D)

            # rms_rot64_only
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.rms_rot64_only)
                set_buf!(enc, h_gpu, 1); set_buf!(enc, w_gpu, 2); set_buf!(enc, xr_gpu, 3)
                dispatch_tg!(enc, M, 1, 256, 1)
            end)
            xr_got = Float64.(Array(xr_gpu))
            xr_ref = zeros(Float64, M * D)
            for m in 1:M
                row_off = (m - 1) * D
                xn = rms_norm_f16_vec(@view(h_host[(row_off + 1):(row_off + D)]), w_host; quant_f16=true)
                for b in 0:79
                    idx = (row_off + b * 64 + 1):(row_off + (b + 1) * 64)
                    xr_ref[idx] .= fwht_pow2_cpu(@view(xn[(b * 64 + 1):((b + 1) * 64)]))
                end
            end
            err_rms = maximum(abs.(xr_got .- xr_ref))
            @test err_rms < 5e-3
            record_result!(results, "rms_rot64_only", err_rms, (time() - t0) * 1000.0)

            # rms_rot64_f32_f16
            t0 = time()
            fill!(xr_gpu, Float16(0))
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.rms_rot64_f32_f16)
                set_buf!(enc, h_gpu, 1); set_buf!(enc, w_gpu, 2); set_buf!(enc, x32_gpu, 3); set_buf!(enc, xr_gpu, 4)
                dispatch_tg!(enc, M, 1, 256, 1)
            end)
            x32_got = Float64.(Array(x32_gpu))
            xr_got2 = Float64.(Array(xr_gpu))
            x32_ref = zeros(Float64, M * D)
            for m in 1:M
                row_off = (m - 1) * D
                x32_ref[(row_off + 1):(row_off + D)] .= rms_norm_f16_vec(@view(h_host[(row_off + 1):(row_off + D)]), w_host; quant_f16=true)
            end
            err_f32 = max(maximum(abs.(x32_got .- x32_ref)), maximum(abs.(xr_got2 .- xr_ref)))
            @test err_f32 < 5e-3
            record_result!(results, "rms_rot64_f32_f16", err_f32, (time() - t0) * 1000.0)

            # rot64_f16 (including involution rot64(rot64(x)) == x)
            stride = 6144
            M_r = 2
            r_in_host = Float16.(0.4 .* randn(rng, Float32, M_r * stride))
            r_in = MtlVector(r_in_host)
            r_out = Metal.zeros(Float16, M_r * stride)
            r_inv = Metal.zeros(Float16, M_r * stride)
            u1 = UInt32[UInt32(stride)]
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.rot64_f16)
                set_buf!(enc, r_in, 1); set_buf!(enc, r_out, 2); _set_u32!(enc, u1, 1, 3)
                dispatch_tg!(enc, stride ÷ 64, M_r, 64, 1)
            end)
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.rot64_f16)
                set_buf!(enc, r_out, 1); set_buf!(enc, r_inv, 2); _set_u32!(enc, u1, 1, 3)
                dispatch_tg!(enc, stride ÷ 64, M_r, 64, 1)
            end)
            r_got = Float64.(Array(r_out))
            r_ref = zeros(Float64, M_r * stride)
            for m in 1:M_r, b in 0:(stride ÷ 64 - 1)
                idx = ((m - 1) * stride + b * 64 + 1):((m - 1) * stride + (b + 1) * 64)
                r_ref[idx] .= fwht_pow2_cpu(@view(r_in_host[idx]))
            end
            err_rot = maximum(abs.(r_got .- r_ref))
            err_inv = maximum(abs.(Float64.(Array(r_inv)) .- Float64.(r_in_host)))
            @test err_rot < 5e-3
            @test err_inv < 5e-3
            record_result!(results, "rot64_f16", max(err_rot, err_inv), (time() - t0) * 1000.0)

            # geodesic_rotate_f16 (per_row = 1, row_off = 1, preserving ||h||)
            u_raw = randn(rng, Float32, D)
            u_unit = Float32.(u_raw ./ sqrt(sum(Float64.(u_raw) .^ 2)))
            thetas = [0.17, 0.25]
            cs_host = Float32[cos(thetas[1]), sin(thetas[1]), cos(thetas[2]), sin(thetas[2])]
            h_geo_init = Float16.(0.6 .* randn(rng, Float32, M * D))
            h_geo = MtlVector(h_geo_init)
            u_gpu = MtlVector(u_unit)
            cs_gpu = MtlVector(cs_host)
            cfg_geo = UInt32[UInt32(1), UInt32(1), UInt32(0), UInt32(0)]
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.geodesic_rotate_f16)
                set_buf!(enc, h_geo, 1); set_buf!(enc, u_gpu, 2); set_buf!(enc, cs_gpu, 3)
                _set_u32!(enc, cfg_geo, 4, 4)
                dispatch_tg!(enc, 2, 1, 256, 1)
            end)
            h_geo_got = Float64.(Array(h_geo))
            max_err_geo = 0.0
            # Row 1 (index 0) untouched; rows 2 & 3 rotated
            @test maximum(abs.(h_geo_got[1:D] .- Float64.(h_geo_init[1:D]))) == 0.0
            for r_i in 1:2
                row_slice = (r_i * D + 1):((r_i + 1) * D)
                h0 = Float64.(h_geo_init[row_slice])
                hn = sqrt(sum(h0 .* h0))
                proj = sum(Float64.(u_unit) .* h0) / hn
                vp = Float64.(u_unit) .- proj .* (h0 ./ hn)
                vp_unit = vp ./ sqrt(sum(vp .* vp))
                h_ref = cos(thetas[r_i]) .* h0 .+ (sin(thetas[r_i]) * hn) .* vp_unit
                h_gpu_r = h_geo_got[row_slice]
                max_err_geo = max(max_err_geo, maximum(abs.(h_gpu_r .- h_ref)))
                rel_norm_err = abs(sqrt(sum(h_gpu_r .* h_gpu_r)) - hn) / hn
                @test rel_norm_err < 1e-3
            end
            @test max_err_geo < 5e-3
            record_result!(results, "geodesic_rotate_f16", max_err_geo, (time() - t0) * 1000.0)
        end

        # ----------------------------------------------------------------------
        # 3. Spherical 4-bit & 8-bit Matvec / Prefill (swz8 & swz32)
        # ----------------------------------------------------------------------
        @testset "3. Spherical swz8 & swz32 Matvec / Prefill" begin
            R_u4 = 72 # non-multiple of 32 tests tail boundary
            K_sz = 256 # n_kg = 4
            M_pf = 70  # non-multiple of 64 tests BM=64 tail
            n_rblk = R_u4 ÷ 8
            n_kg = K_sz ÷ 64

            # u4 synthetic weights & activations
            W_idx = rand(rng, 0:15, R_u4, K_sz)
            G_u4 = Float16.(0.05 .+ 0.25 .* rand(rng, Float32, R_u4, n_kg))
            w_swz_u4, g_swz_u4 = pack_swz8_u4_cpu(W_idx, G_u4)
            W_deq_u4 = zeros(Float64, R_u4, K_sz)
            for r in 1:R_u4, kg in 1:n_kg, c in 1:64
                W_deq_u4[r, (kg - 1) * 64 + c] = Float64(Float16(LUT16_REF[W_idx[r, (kg - 1) * 64 + c] + 1])) * Float64(G_u4[r, kg])
            end

            x_host = Float16.(0.5 .* randn(rng, Float32, M_pf, K_sz)) # column-major [M_pf, K_sz]; C row-major needs [K_sz, M_pf]
            # Flatten as C row-major [M_pf, K_sz]
            x_c = vec(permutedims(x_host, (2, 1)))
            x_gpu = MtlVector(x_c)
            wu4_gpu = MtlVector(w_swz_u4)
            gu4_gpu = MtlVector(g_swz_u4)

            # sph_qmv_swz8_u4_m1 (M=1, testing out_stride = R_u4)
            y_m1 = Metal.zeros(Float16, R_u4)
            dims_qmv = UInt32[UInt32(n_rblk), UInt32(R_u4), UInt32(n_kg), UInt32(R_u4)]
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.sph_qmv_swz8_u4_m1)
                set_buf!(enc, x_gpu, 1); set_buf!(enc, wu4_gpu, 2); set_buf!(enc, gu4_gpu, 3); set_buf!(enc, y_m1, 4)
                _set_u32!(enc, dims_qmv, 4, 5)
                dispatch_tg!(enc, 1, (n_rblk + 1) ÷ 2, 32, 2)
            end)
            y_m1_ref = W_deq_u4 * Float64.(vec(x_host[1, :]))
            err_qmv_u4 = maximum(abs.(Float64.(Array(y_m1)) .- y_m1_ref))
            @test err_qmv_u4 < 2e-2
            record_result!(results, "sph_qmv_swz8_u4_m1", err_qmv_u4, (time() - t0) * 1000.0)

            # sph_prefill_swz8_u4 (M=70)
            y_pf_u4 = Metal.zeros(Float16, M_pf * R_u4)
            dims_pf = UInt32[UInt32(n_rblk), UInt32(R_u4), UInt32(M_pf), UInt32(n_kg)]
            stride_pf = UInt32[UInt32(R_u4)]
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.sph_prefill_swz8_u4)
                set_buf!(enc, x_gpu, 1); set_buf!(enc, wu4_gpu, 2); set_buf!(enc, gu4_gpu, 3); set_buf!(enc, y_pf_u4, 4)
                _set_u32!(enc, dims_pf, 4, 5); _set_u32!(enc, stride_pf, 1, 6)
                dispatch_tg!(enc, (n_rblk + 3) ÷ 4, (M_pf + 63) ÷ 64, 32, 4)
            end)
            y_pf_u4_got = permutedims(reshape(Float64.(Array(y_pf_u4)), R_u4, M_pf), (2, 1))
            y_pf_u4_ref = Float64.(x_host) * transpose(W_deq_u4)
            err_pf_u4 = maximum(abs.(y_pf_u4_got .- y_pf_u4_ref))
            @test err_pf_u4 < 3e-2
            record_result!(results, "sph_prefill_swz8_u4", err_pf_u4, (time() - t0) * 1000.0)

            # i8 synthetic weights & activations
            W_i8 = Int8.(rand(rng, -127:127, R_u4, K_sz))
            G_i8 = Float16.(0.05 .+ 0.25 .* rand(rng, Float32, R_u4, n_kg))
            w_swz_i8, g_swz_i8 = pack_swz8_i8_cpu(W_i8, G_i8)
            W_deq_i8 = zeros(Float64, R_u4, K_sz)
            for r in 1:R_u4, kg in 1:n_kg, c in 1:64
                W_deq_i8[r, (kg - 1) * 64 + c] = (Float64(W_i8[r, (kg - 1) * 64 + c]) * Float64(G_i8[r, kg])) / 127.0
            end
            wi8_gpu = MtlVector(w_swz_i8)
            gi8_gpu = MtlVector(g_swz_i8)

            # sph_qmv_swz8_i8_m1
            y_i8_m1 = Metal.zeros(Float16, R_u4)
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.sph_qmv_swz8_i8_m1)
                set_buf!(enc, x_gpu, 1); set_buf!(enc, wi8_gpu, 2); set_buf!(enc, gi8_gpu, 3); set_buf!(enc, y_i8_m1, 4)
                _set_u32!(enc, dims_qmv, 4, 5)
                dispatch_tg!(enc, 1, (n_rblk + 1) ÷ 2, 32, 2)
            end)
            y_i8_ref = W_deq_i8 * Float64.(vec(x_host[1, :]))
            err_qmv_i8 = maximum(abs.(Float64.(Array(y_i8_m1)) .- y_i8_ref))
            @test err_qmv_i8 < 2e-2
            record_result!(results, "sph_qmv_swz8_i8_m1", err_qmv_i8, (time() - t0) * 1000.0)

            # sph_prefill_swz8_i8 (M=70)
            y_pf_i8 = Metal.zeros(Float16, M_pf * R_u4)
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.sph_prefill_swz8_i8)
                set_buf!(enc, x_gpu, 1); set_buf!(enc, wi8_gpu, 2); set_buf!(enc, gi8_gpu, 3); set_buf!(enc, y_pf_i8, 4)
                _set_u32!(enc, dims_pf, 4, 5); _set_u32!(enc, stride_pf, 1, 6)
                dispatch_tg!(enc, (n_rblk + 3) ÷ 4, (M_pf + 63) ÷ 64, 32, 4)
            end)
            y_pf_i8_got = permutedims(reshape(Float64.(Array(y_pf_i8)), R_u4, M_pf), (2, 1))
            y_pf_i8_ref = Float64.(x_host) * transpose(W_deq_i8)
            err_pf_i8 = maximum(abs.(y_pf_i8_got .- y_pf_i8_ref))
            @test err_pf_i8 < 3e-2
            record_result!(results, "sph_prefill_swz8_i8", err_pf_i8, (time() - t0) * 1000.0)

            # sph_wdown_swz32_u4_m1 (17408 x 5120, 4 splits -> [4, 5120] Float32)
            R_wd, C_wd = 17408, 5120
            W_wd_idx = rand(rng, 0:15, R_wd, C_wd)
            G_wd = Float16.(0.02 .+ 0.06 .* rand(rng, Float32, R_wd, 80))
            w_swz32, g_swz32 = pack_swz32_u4_cpu(W_wd_idx, G_wd)
            c_in_host = Float16.(0.2 .* randn(rng, Float32, R_wd))
            c_gpu = MtlVector(c_in_host)
            w32_gpu = MtlVector(w_swz32)
            g32_gpu = MtlVector(g_swz32)
            out_p_gpu = Metal.zeros(Float32, 4 * C_wd)
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.sph_wdown_swz32_u4_m1)
                set_buf!(enc, c_gpu, 1); set_buf!(enc, w32_gpu, 2); set_buf!(enc, g32_gpu, 3); set_buf!(enc, out_p_gpu, 4)
                dispatch_tg!(enc, 80, 4, 32, 8)
            end)
            out_p_host = reshape(Float64.(Array(out_p_gpu)), C_wd, 4)
            y_wd_got = vec(sum(out_p_host, dims=2))
            # CPU reference: sum_{k=1..17408} c_in[k] * LUT16[W_wd_idx[k, col]+1] * G_wd[k, cb]
            y_wd_ref = zeros(Float64, C_wd)
            c_f64 = Float64.(c_in_host)
            lut_f16 = Float64.(Float16.(LUT16_REF))
            @inbounds for cb in 1:80
                col0 = (cb - 1) * 64
                for j in 1:64
                    col = col0 + j
                    acc = 0.0
                    for k in 1:R_wd
                        acc += c_f64[k] * Float64(G_wd[k, cb]) * lut_f16[W_wd_idx[k, col] + 1]
                    end
                    y_wd_ref[col] = acc
                end
            end
            err_wd = maximum(abs.(y_wd_got .- y_wd_ref))
            @test err_wd < 1e-2
            record_result!(results, "sph_wdown_swz32_u4_m1", err_wd, (time() - t0) * 1000.0)
        end

        # ----------------------------------------------------------------------
        # 4. SwiGLU & Multi-Row 2-Stage Argmax
        # ----------------------------------------------------------------------
        @testset "4. SwiGLU & Argmax Stage1/Stage2" begin
            M_sg = 3
            gu_c = Float16.(randn(rng, Float32, 34816, M_sg)) # C row-major [M_sg, 34816]
            gu_gpu = MtlVector(vec(gu_c))
            c_out = Metal.zeros(Float16, M_sg * 17408)
            u_m = UInt32[UInt32(M_sg)]
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.swiglu_f16)
                set_buf!(enc, gu_gpu, 1); set_buf!(enc, c_out, 2); _set_u32!(enc, u_m, 1, 3)
                dispatch_tg!(enc, 68, M_sg, 256, 1)
            end)
            c_got = reshape(Float64.(Array(c_out)), 17408, M_sg)
            g_f = Float64.(gu_c[1:17408, :])
            u_f = Float64.(gu_c[17409:34816, :])
            c_ref = Float64.(Float16.((g_f ./ (1.0 .+ exp.(-g_f))) .* u_f))
            err_sg = maximum(abs.(c_got .- c_ref))
            @test err_sg < 2e-2
            record_result!(results, "swiglu_f16", err_sg, (time() - t0) * 1000.0)

            M_am = 4
            n_v = 248320
            logits_c = Float32.(randn(rng, Float32, n_v, M_am))
            planted_0based = [0, 65535, 131072, 248319]
            for m in 1:M_am
                logits_c[planted_0based[m] + 1, m] = 100.0f0 + Float32(m)
            end
            lg_gpu = MtlVector(vec(logits_c))
            p_val = Metal.zeros(Float32, M_am * 256)
            p_idx = Metal.zeros(Int32, M_am * 256)
            out_tok = MtlVector(zeros(Int32, M_am))
            uv = UInt32[UInt32(n_v)]
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.argmax_stage1)
                set_buf!(enc, lg_gpu, 1); set_buf!(enc, p_val, 2); set_buf!(enc, p_idx, 3); _set_u32!(enc, uv, 1, 4)
                dispatch_tg!(enc, 256, M_am, 256, 1)
                set_pso!(enc, pipes.argmax_stage2)
                set_buf!(enc, p_val, 1); set_buf!(enc, p_idx, 2); set_buf!(enc, out_tok, 3)
                dispatch_tg!(enc, M_am, 1, 256, 1)
            end)
            toks_got = Int.(Array(out_tok))
            err_am = Float64(maximum(abs.(toks_got .- planted_0based)))
            @test toks_got == planted_0based
            record_result!(results, "argmax_stage1_stage2", err_am, (time() - t0) * 1000.0)
        end

        # ----------------------------------------------------------------------
        # 5. 4-bit Spherical TieredKV & CAT(0) v2 Hyperbolic Indexing
        # ----------------------------------------------------------------------
        @testset "5. TieredKV & CAT(0) v2 Kernels" begin
            max_seq = 5120
            max_blks = 80 # 80 * 64 = 5120 (> 65 triggers CAT(0) v2 top-64 sparse mode)
            cos_h, sin_h = build_rope_cos_sin(max_seq)
            cos_gpu = MtlVector(cos_h)
            sin_gpu = MtlVector(sin_h)

            sink_k = Metal.zeros(Float16, 4 * 64 * 256)
            sink_v = Metal.zeros(Float16, 4 * 64 * 256)
            rec_k  = Metal.zeros(Float16, 4 * 1024 * 256)
            rec_v  = Metal.zeros(Float16, 4 * 1024 * 256)
            k_code = Metal.zeros(UInt32, 4 * max_seq * 32)
            k_sc   = Metal.zeros(Float16, 4 * max_seq * 4)
            v_code = Metal.zeros(UInt32, 4 * max_seq * 32)
            v_sc   = Metal.zeros(Float16, 4 * max_seq * 4)
            cat0_poles = Metal.zeros(Float16, 4 * max_blks * 2 * 192)

            # 5a. fullattn_qkv_prep_write_tkv
            M_kv = 4
            kv_pos_base = 0
            rope_pos_base = 7
            qkv_c = Float16.(0.5 .* randn(rng, Float32, 14336, M_kv))
            qn_h = Float32.(0.7 .+ 0.5 .* rand(rng, Float32, 256))
            kn_h = Float32.(0.7 .+ 0.5 .* rand(rng, Float32, 256))
            qkv_gpu = MtlVector(vec(qkv_c))
            qn_gpu = MtlVector(qn_h)
            kn_gpu = MtlVector(kn_h)
            q_out = Metal.zeros(Float16, M_kv * 24 * 256)
            q_rot = Metal.zeros(Float16, M_kv * 24 * 256)
            gate_o = Metal.zeros(Float16, M_kv * 6144)
            pm_tkv = UInt32[UInt32(kv_pos_base), UInt32(max_seq), UInt32(rope_pos_base), UInt32(0)]

            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.fullattn_qkv_prep_write_tkv)
                set_buf!(enc, qkv_gpu, 1); set_buf!(enc, qn_gpu, 2); set_buf!(enc, kn_gpu, 3)
                set_buf!(enc, cos_gpu, 4); set_buf!(enc, sin_gpu, 5)
                set_buf!(enc, q_out, 6);   set_buf!(enc, q_rot, 7);  set_buf!(enc, gate_o, 8)
                set_buf!(enc, sink_k, 9);  set_buf!(enc, sink_v, 10)
                set_buf!(enc, rec_k, 11);  set_buf!(enc, rec_v, 12)
                set_buf!(enc, k_code, 13); set_buf!(enc, k_sc, 14)
                set_buf!(enc, v_code, 15); set_buf!(enc, v_sc, 16)
                _set_u32!(enc, pm_tkv, 4, 17)
                dispatch_tg!(enc, 28, M_kv, 256, 1)
            end)

            q_out_h = reshape(Float64.(Array(q_out)), 256, 24, M_kv)
            q_rot_h = reshape(Float64.(Array(q_rot)), 256, 24, M_kv)
            gate_h  = reshape(Float64.(Array(gate_o)), 256, 24, M_kv)
            sk_h    = reshape(Float64.(Array(sink_k)), 256, 64, 4)
            sv_h    = reshape(Float64.(Array(sink_v)), 256, 64, 4)
            rk_h    = reshape(Float64.(Array(rec_k)), 256, 1024, 4)
            rv_h    = reshape(Float64.(Array(rec_v)), 256, 1024, 4)
            kc_h    = reshape(Array(k_code), 32, max_seq, 4)
            ks_h    = reshape(Array(k_sc), 4, max_seq, 4)
            vc_h    = reshape(Array(v_code), 32, max_seq, 4)
            vs_h    = reshape(Array(v_sc), 4, max_seq, 4)

            err_tkv = 0.0
            for m in 1:M_kv
                rpos = rope_pos_base + (m - 1)
                c_r = Float64.(cos_h[(rpos * 64 + 1):(rpos * 64 + 64)])
                s_r = Float64.(sin_h[(rpos * 64 + 1):(rpos * 64 + 64)])
                for h in 1:24
                    in_off = (h - 1) * 512
                    q_norm = rms_norm_f16_vec(@view(qkv_c[(in_off + 1):(in_off + 256), m]), qn_h; quant_f16=false)
                    q_roped = copy(q_norm)
                    for i in 1:32
                        x1 = q_norm[i]; x2 = q_norm[32 + i]
                        q_roped[i]      = x1 * c_r[i]      - x2 * s_r[i]
                        q_roped[32 + i] = x2 * c_r[32 + i] + x1 * s_r[32 + i]
                    end
                    q_roped_f16 = Float64.(Float16.(q_roped))
                    g_raw = Float64.(qkv_c[(in_off + 257):(in_off + 512), m])
                    g_ref = Float64.(Float16.(1.0 ./ (1.0 .+ exp.(-g_raw))))
                    q_rot_ref = rk_h64_paley192_cpu(q_roped_f16)
                    err_tkv = max(err_tkv,
                        maximum(abs.(q_out_h[:, h, m] .- q_roped_f16)),
                        maximum(abs.(gate_h[:, h, m] .- g_ref)),
                        maximum(abs.(q_rot_h[:, h, m] .- q_rot_ref)),
                    )
                end
                kvp = kv_pos_base + m
                for hk in 1:4
                    k_in_off = 12288 + (hk - 1) * 256
                    k_norm = rms_norm_f16_vec(@view(qkv_c[(k_in_off + 1):(k_in_off + 256), m]), kn_h; quant_f16=false)
                    k_roped = copy(k_norm)
                    for i in 1:32
                        x1 = k_norm[i]; x2 = k_norm[32 + i]
                        k_roped[i]      = x1 * c_r[i]      - x2 * s_r[i]
                        k_roped[32 + i] = x2 * c_r[32 + i] + x1 * s_r[32 + i]
                    end
                    k_ref = Float64.(Float16.(k_roped))
                    v_ref = Float64.(qkv_c[(13312 + (hk - 1) * 256 + 1):(13312 + hk * 256), m])
                    err_tkv = max(err_tkv,
                        maximum(abs.(sk_h[:, kvp, hk] .- k_ref)),
                        maximum(abs.(sv_h[:, kvp, hk] .- v_ref)),
                        maximum(abs.(rk_h[:, kvp, hk] .- k_ref)),
                        maximum(abs.(rv_h[:, kvp, hk] .- v_ref)),
                    )
                    # Dequantize written k_code/v_code and verify inverse R_K / R_256 reconstruction accuracy
                    k_dq = rk_h64_paley192_cpu(dequant_s63_tok(kc_h[:, kvp, hk], ks_h[:, kvp, hk], LUT16_REF))
                    v_dq = r256_cpu(dequant_s63_tok(vc_h[:, kvp, hk], vs_h[:, kvp, hk], LUT16_REF))
                    k_rel = sqrt(sum((k_dq .- k_ref) .^ 2)) / max(sqrt(sum(k_ref .^ 2)), 1e-6)
                    v_rel = sqrt(sum((v_dq .- v_ref) .^ 2)) / max(sqrt(sum(v_ref .^ 2)), 1e-6)
                    @test k_rel < 0.18
                    @test v_rel < 0.18
                end
            end
            @test err_tkv < 5e-3
            record_result!(results, "fullattn_qkv_prep_write_tkv", err_tkv, (time() - t0) * 1000.0)

            # 5b. cat0_build_poles_ring (sink_k blk 0 and rec_k blks 1..15)
            sink_full = Float16.(0.5 .* randn(rng, Float32, 256, 64, 4))
            rec_full  = Float16.(0.5 .* randn(rng, Float32, 256, 1024, 4))
            copyto!(sink_k, vec(sink_full))
            copyto!(rec_k, vec(rec_full))
            build_cnt = 16
            cfg_poles = UInt32[UInt32(0), UInt32(max_blks), UInt32(0), UInt32(0)]
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.cat0_build_poles_ring)
                set_buf!(enc, sink_k, 1); set_buf!(enc, rec_k, 2); set_buf!(enc, cat0_poles, 3)
                _set_u32!(enc, cfg_poles, 4, 4)
                dispatch_tg!(enc, build_cnt, 4, 192, 1)
            end)
            poles_got = reshape(Float64.(Array(cat0_poles)), 192, 2, max_blks, 4)
            err_poles = 0.0
            for hk in 1:4, blk in 0:(build_cnt - 1), half_i in 0:1
                t_off = half_i * 32
                B = Matrix{Float64}(undef, 192, 32)
                for t in 0:31
                    if blk == 0
                        B[:, t + 1] .= Float64.(sink_full[65:256, t_off + t + 1, hk])
                    else
                        slot = ((blk * 64 + t_off + t) & 1023) + 1
                        B[:, t + 1] .= Float64.(rec_full[65:256, slot, hk])
                    end
                end
                c_mean = vec(mean(B, dims=2))
                n2 = vec(sum((B .- c_mean) .^ 2, dims=1))
                max_n2 = max(maximum(n2), 1e-12)
                u_n2 = min.(n2 .* ((0.96^2) / max_n2), 0.999)
                gam = 1.0 ./ sqrt.(1.0 .- u_n2)
                m_h = (B * gam) ./ max(sum(gam), 1e-12)
                err_poles = max(err_poles, maximum(abs.(poles_got[:, half_i + 1, blk + 1, hk] .- m_h)))
            end
            @test err_poles < 5e-3
            record_result!(results, "cat0_build_poles_ring", err_poles, (time() - t0) * 1000.0)

            # 5c & 5d. cat0_dots_parallel & cat0_softmax_top16 (n_blks = 74 > 65)
            pos_test = 5000 # recent = (5000-256)&~63 = 4736 -> n_blks = 74
            n_blks_cat = (pos_test - 256) ÷ 64 # 74
            M_q = 2
            poles_all = Float16.(0.25 .* randn(rng, Float32, 192, 2, max_blks, 4))
            q_src_h = Float16.(0.5 .* randn(rng, Float32, 256, 24, M_q))
            # Plant hot poles at blocks 11 and 47 (0-based) for every KV head so top_blks must select them
            planted_blks = [11, 47]
            for hk in 1:4, pb in planted_blks
                q_dir = Float64.(q_src_h[65:256, (hk - 1) * 6 + 1, 1])
                poles_all[:, 1, pb + 1, hk] .= Float16.(3.0 .* q_dir ./ max(sqrt(sum(q_dir .^ 2)), 1e-6))
            end
            copyto!(cat0_poles, vec(poles_all))
            q_src_gpu = MtlVector(vec(q_src_h))
            sc_buf = Metal.zeros(Float32, M_q * 4 * 6 * max_blks)
            best_sc = Metal.zeros(Float32, M_q * 4 * max_blks)
            top_blks = Metal.zeros(Int32, M_q * 4 * 64)

            cfg_dots = UInt32[UInt32(n_blks_cat), UInt32(max_blks), UInt32(M_q), UInt32(0)]
            n_blk_tgs = ((n_blks_cat - 1) + 63) ÷ 64
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.cat0_dots_parallel)
                set_buf!(enc, q_src_gpu, 1); set_buf!(enc, cat0_poles, 2); set_buf!(enc, sc_buf, 3)
                _set_u32!(enc, cfg_dots, 4, 4)
                dispatch_tg!(enc, n_blk_tgs, 4, 64, 1)
            end)
            sc_got = reshape(Float64.(Array(sc_buf)), max_blks, 6, 4, M_q)
            err_dots = 0.0
            for m_q in 1:M_q, hk in 1:4, g in 1:6
                qv = Float64.(q_src_h[65:256, (hk - 1) * 6 + g, m_q])
                for b in 1:(n_blks_cat - 1)
                    d0 = sum(qv .* Float64.(poles_all[:, 1, b + 1, hk]))
                    d1 = sum(qv .* Float64.(poles_all[:, 2, b + 1, hk]))
                    ref_v = max(d0, d1) * 0.0625
                    err_dots = max(err_dots, abs(sc_got[b + 1, g, hk, m_q] - ref_v))
                end
            end
            @test err_dots < 2e-5
            record_result!(results, "cat0_dots_parallel", err_dots, (time() - t0) * 1000.0)

            cfg_top = UInt32[UInt32(pos_test), UInt32(max_blks), UInt32(0), UInt32(0)]
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.cat0_softmax_top16)
                set_buf!(enc, sc_buf, 1); set_buf!(enc, best_sc, 2); set_buf!(enc, top_blks, 3)
                _set_u32!(enc, cfg_top, 4, 4)
                dispatch_tg!(enc, 4, M_q, 256, 1)
            end)
            top_got = reshape(Int.(Array(top_blks)), 64, 4, M_q)
            for m_q in 1:M_q, hk in 1:4
                blks = top_got[:, hk, m_q]
                @test length(unique(blks)) == 64
                @test all(1 .<= blks .< (n_blks_cat + m_q - 1))
                @test !(0 in blks)
            end
            for hk in 1:4, pb in planted_blks
                @test pb in top_got[:, hk, 1]
            end
            record_result!(results, "cat0_softmax_top16", 0.0, (time() - t0) * 1000.0)

            # 5e. fullattn_far_k4v4_gqa6 (test with CAT(0) sparse over 4096 far toks!)
            # Populate k_code/k_sc/v_code/v_sc deterministically with 4-bit indices & scales
            kc_far = rand(rng, UInt32, 32, max_seq, 4)
            vc_far = rand(rng, UInt32, 32, max_seq, 4)
            ks_far = Float16.(0.05 .+ 0.25 .* rand(rng, Float32, 4, max_seq, 4))
            vs_far = Float16.(0.05 .+ 0.25 .* rand(rng, Float32, 4, max_seq, 4))
            copyto!(k_code, vec(kc_far)); copyto!(k_sc, vec(ks_far))
            copyto!(v_code, vec(vc_far)); copyto!(v_sc, vec(vs_far))
            q_far_h = Float16.(0.4 .* randn(rng, Float32, 256, 24, M_q))
            q_far_gpu = MtlVector(vec(q_far_h))
            pm_gpu = Metal.zeros(Float32, M_q * 24 * 20)
            pl_gpu = Metal.zeros(Float32, M_q * 24 * 20)
            pacc_gpu = Metal.zeros(Float32, M_q * 24 * 20 * 256)
            cfg_far = UInt32[UInt32(pos_test), UInt32(max_seq), UInt32(1), UInt32(0)]

            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.fullattn_far_k4v4_gqa6)
                set_buf!(enc, q_far_gpu, 1)
                set_buf!(enc, k_code, 2); set_buf!(enc, k_sc, 3)
                set_buf!(enc, v_code, 4); set_buf!(enc, v_sc, 5)
                set_buf!(enc, top_blks, 6); set_buf!(enc, pm_gpu, 7); set_buf!(enc, pl_gpu, 8); set_buf!(enc, pacc_gpu, 9)
                _set_u32!(enc, cfg_far, 4, 10)
                dispatch_tg3!(enc, 4, 16, M_q, 32, 6, 1)
            end)
            pm_got   = reshape(Float64.(Array(pm_gpu)), 20, 24, M_q)
            pl_got   = reshape(Float64.(Array(pl_gpu)), 20, 24, M_q)
            pacc_got = reshape(Float64.(Array(pacc_gpu)), 256, 20, 24, M_q)

            err_far = 0.0
            for m_q in 1:M_q, h_q in 1:24
                hk = ((h_q - 1) ÷ 6) + 1
                qv = Float64.(q_far_h[:, h_q, m_q])
                # Merge the 16 Far splits on GPU output
                m_max = maximum(pm_got[1:16, h_q, m_q])
                w_sp = exp.(pm_got[1:16, h_q, m_q] .- m_max)
                l_gpu = sum(pl_got[1:16, h_q, m_q] .* w_sp)
                out_gpu = (pacc_got[:, 1:16, h_q, m_q] * w_sp) ./ l_gpu

                # CPU exact attention over the 64 CAT(0)-selected blocks (4096 tokens)
                blks = top_got[:, hk, m_q]
                scores = Vector{Float64}(undef, 4096)
                vals_mat = Matrix{Float64}(undef, 256, 4096)
                @inbounds for bi in 1:64
                    b0 = blks[bi]
                    for ti in 0:63
                        idx_tok = (bi - 1) * 64 + ti + 1
                        tp = (b0 << 6) + ti + 1 # 1-based into [1..max_seq]
                        kd = dequant_s63_tok(@view(kc_far[:, tp, hk]), @view(ks_far[:, tp, hk]), LUT16_REF)
                        vd = dequant_s63_tok(@view(vc_far[:, tp, hk]), @view(vs_far[:, tp, hk]), LUT16_REF)
                        scores[idx_tok] = sum(qv .* kd) * 0.0625
                        vals_mat[:, idx_tok] .= vd
                    end
                end
                sm_max = maximum(scores)
                probs = exp.(scores .- sm_max)
                probs ./= sum(probs)
                out_ref = r256_cpu(vals_mat * probs)
                err_far = max(err_far, maximum(abs.(out_gpu .- out_ref)))
            end
            @test err_far < 1e-3
            record_result!(results, "fullattn_far_k4v4_gqa6", err_far, (time() - t0) * 1000.0)
        end

        # ----------------------------------------------------------------------
        # 6. GatedDeltaNet (GDN) Kernels: Prefill, Prep, Recurrence, Verify+Commit
        # ----------------------------------------------------------------------
        @testset "6. GatedDeltaNet (GDN) Kernels" begin
            Tc = 4
            # 6a. dn_conv_silu_prefill
            qkvz_c = Float16.(0.4 .* randn(rng, Float32, 16384, Tc))
            ch0_h  = Float32.(0.3 .* randn(rng, Float32, 10240, 3)) # C [3, 10240]
            cw_h   = Float32.(0.25 .* randn(rng, Float32, 4, 10240)) # C [10240, 4]
            qkvz_gpu = MtlVector(vec(qkvz_c))
            ch_gpu   = MtlVector(vec(ch0_h))
            cw_gpu   = MtlVector(vec(cw_h))
            ca_gpu   = Metal.zeros(Float32, Tc * 10240)
            u_tc     = UInt32[UInt32(Tc)]

            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.dn_conv_silu_prefill)
                set_buf!(enc, qkvz_gpu, 1); set_buf!(enc, ch_gpu, 2); set_buf!(enc, cw_gpu, 3); set_buf!(enc, ca_gpu, 4)
                _set_u32!(enc, u_tc, 1, 5)
                dispatch_tg!(enc, 40, 1, 256, 1)
            end)
            ca_got = reshape(Float64.(Array(ca_gpu)), 10240, Tc)
            ch_got = reshape(Float64.(Array(ch_gpu)), 10240, 3)

            ca_ref = zeros(Float64, 10240, Tc)
            ch_ref = Float64.(copy(ch0_h))
            for t in 1:Tc
                qv = Float64.(qkvz_c[1:10240, t])
                co = ch_ref[:, 1] .* Float64.(cw_h[1, :]) .+ ch_ref[:, 2] .* Float64.(cw_h[2, :]) .+ ch_ref[:, 3] .* Float64.(cw_h[3, :]) .+ qv .* Float64.(cw_h[4, :])
                ca_ref[:, t] .= co ./ (1.0 .+ exp.(-co))
                ch_ref[:, 1] .= ch_ref[:, 2]
                ch_ref[:, 2] .= ch_ref[:, 3]
                ch_ref[:, 3] .= qv
            end
            err_conv = max(maximum(abs.(ca_got .- ca_ref)), maximum(abs.(ch_got .- ch_ref)))
            @test err_conv < 2e-6
            record_result!(results, "dn_conv_silu_prefill", err_conv, (time() - t0) * 1000.0)

            # 6b. dn_prep_qk_db
            ab_c      = Float32.(0.5 .* randn(rng, Float32, 96, Tc))
            dt_b_h    = Float32.(0.2 .* randn(rng, Float32, 48))
            neg_exp_h = Float32.(-0.05 .- 0.4 .* rand(rng, Float32, 48))
            ab_gpu = MtlVector(vec(ab_c)); dt_gpu = MtlVector(dt_b_h); ne_gpu = MtlVector(neg_exp_h)
            qr_gpu = Metal.zeros(Float32, Tc * 48 * 128)
            kr_gpu = Metal.zeros(Float32, Tc * 48 * 128)
            vr_gpu = Metal.zeros(Float32, Tc * 48 * 128)
            dec_gpu = Metal.zeros(Float32, Tc * 48)
            bet_gpu = Metal.zeros(Float32, Tc * 48)

            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.dn_prep_qk_db)
                set_buf!(enc, ca_gpu, 1); set_buf!(enc, ab_gpu, 2); set_buf!(enc, dt_gpu, 3); set_buf!(enc, ne_gpu, 4)
                set_buf!(enc, qr_gpu, 5); set_buf!(enc, kr_gpu, 6); set_buf!(enc, vr_gpu, 7)
                set_buf!(enc, dec_gpu, 8); set_buf!(enc, bet_gpu, 9)
                dispatch_tg!(enc, 48, Tc, 128, 1)
            end)
            qr_got  = reshape(Float64.(Array(qr_gpu)), 128, 48, Tc)
            kr_got  = reshape(Float64.(Array(kr_gpu)), 128, 48, Tc)
            vr_got  = reshape(Float64.(Array(vr_gpu)), 128, 48, Tc)
            dec_got = reshape(Float64.(Array(dec_gpu)), 48, Tc)
            bet_got = reshape(Float64.(Array(bet_gpu)), 48, Tc)

            qr_ref = zeros(Float64, 128, 48, Tc)
            kr_ref = zeros(Float64, 128, 48, Tc)
            vr_ref = zeros(Float64, 128, 48, Tc)
            dec_ref = zeros(Float64, 48, Tc)
            bet_ref = zeros(Float64, 48, Tc)
            inv_sqrt128 = 0.08838834764831845
            for t in 1:Tc, h in 1:48
                kh = ((h - 1) ÷ 3) + 1
                qv = ca_ref[((kh - 1) * 128 + 1):(kh * 128), t]
                kv = ca_ref[(2048 + (kh - 1) * 128 + 1):(2048 + kh * 128), t]
                vv = ca_ref[(4096 + (h - 1) * 128 + 1):(4096 + h * 128), t]
                rq = inv_sqrt128 / sqrt(sum(qv .* qv) + 1e-6)
                rk = 1.0 / sqrt(sum(kv .* kv) + 1e-6)
                qr_ref[:, h, t] .= qv .* rq
                kr_ref[:, h, t] .= kv .* rk
                vr_ref[:, h, t] .= vv
                xsp = Float64(ab_c[h, t]) + Float64(dt_b_h[h])
                sp = max(xsp, 0.0) + log(1.0 + exp(-abs(xsp)))
                dec_ref[h, t] = exp(Float64(neg_exp_h[h]) * sp)
                bet_ref[h, t] = 1.0 / (1.0 + exp(-Float64(ab_c[48 + h, t])))
            end
            err_prep = max(
                maximum(abs.(qr_got .- qr_ref)),
                maximum(abs.(kr_got .- kr_ref)),
                maximum(abs.(vr_got .- vr_ref)),
                maximum(abs.(dec_got .- dec_ref)),
                maximum(abs.(bet_got .- bet_ref)),
            )
            @test err_prep < 2e-6
            record_result!(results, "dn_prep_qk_db", err_prep, (time() - t0) * 1000.0)

            # 6c. dn_recurrence_inplace (compare Tc=4 and Tc=pick+1 against CPU FP64!)
            S0_c = Float32.(0.15 .* randn(rng, Float32, 128, 128, 48)) # C [48, 128(row), 128(col_v)]
            S_gpu = MtlVector(vec(S0_c))
            ot_gpu = Metal.zeros(Float32, Tc * 48 * 128)
            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.dn_recurrence_inplace)
                set_buf!(enc, S_gpu, 1); set_buf!(enc, qr_gpu, 2); set_buf!(enc, kr_gpu, 3)
                set_buf!(enc, vr_gpu, 4); set_buf!(enc, dec_gpu, 5); set_buf!(enc, bet_gpu, 6)
                set_buf!(enc, ot_gpu, 7); _set_u32!(enc, u_tc, 1, 8)
                dispatch_tg!(enc, 4, 48, 128, 1)
            end)
            S_got  = reshape(Float64.(Array(S_gpu)), 128, 128, 48)
            ot_got = reshape(Float64.(Array(ot_gpu)), 128, 48, Tc)

            S_ref = Float64.(copy(S0_c))
            ot_ref = zeros(Float64, 128, 48, Tc)
            # In C [48, r(128), col_v(128)], Julia col-major dim 1 is col_v, dim 2 is r!
            S_pick2_ref = zeros(Float64, 128, 128, 48)
            for t in 1:Tc
                for h in 1:48
                    d = dec_ref[h, t]; b = bet_ref[h, t]
                    S_h = @view(S_ref[:, :, h]) # [col_v, r]
                    S_h .*= d
                    kv = S_h * @view(kr_ref[:, h, t]) # [col_v]
                    dv = (@view(vr_ref[:, h, t]) .- kv) .* b
                    S_h .+= dv * transpose(@view(kr_ref[:, h, t]))
                    ot_ref[:, h, t] .= S_h * @view(qr_ref[:, h, t])
                end
                if t == 3 # matches 0-based pick = 2 (3 steps)
                    S_pick2_ref .= S_ref
                end
            end
            err_rec = max(maximum(abs.(ot_got .- ot_ref)), maximum(abs.(S_got .- S_ref)))
            @test err_rec < 5e-6
            record_result!(results, "dn_recurrence_inplace", err_rec, (time() - t0) * 1000.0)

            # 6d. Speculative non-destructive dn_conv_silu_verify_k + dn_verify_recurrence_k + dn_commit_state
            ch0_gpu    = MtlVector(vec(ch0_h))
            ca_ver_gpu = Metal.zeros(Float32, Tc * 10240)
            ch_stack   = Metal.zeros(Float32, Tc * 30720)
            S_ver_gpu  = MtlVector(vec(S0_c))
            dv_stack   = Metal.zeros(Float32, Tc * 48 * 128)
            ot_ver_gpu = Metal.zeros(Float32, Tc * 48 * 128)
            ch_dst_gpu = MtlVector(vec(ch0_h))
            pick_u     = UInt32[UInt32(2)] # commit first 3 steps (indices 0, 1, 2)

            t0 = time()
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.dn_conv_silu_verify_k)
                set_buf!(enc, qkvz_gpu, 1); set_buf!(enc, ch0_gpu, 2); set_buf!(enc, cw_gpu, 3)
                set_buf!(enc, ca_ver_gpu, 4); set_buf!(enc, ch_stack, 5); _set_u32!(enc, u_tc, 1, 6)
                dispatch_tg!(enc, 40, 1, 256, 1)

                set_pso!(enc, pipes.dn_verify_recurrence_k)
                set_buf!(enc, S_ver_gpu, 1); set_buf!(enc, qr_gpu, 2); set_buf!(enc, kr_gpu, 3)
                set_buf!(enc, vr_gpu, 4); set_buf!(enc, dec_gpu, 5); set_buf!(enc, bet_gpu, 6)
                set_buf!(enc, dv_stack, 7); set_buf!(enc, ot_ver_gpu, 8); _set_u32!(enc, u_tc, 1, 9)
                dispatch_tg!(enc, 4, 48, 128, 1)
            end)
            # Check non-destructiveness of ch0_gpu and S_ver_gpu before commit!
            @test maximum(abs.(Array(ch0_gpu) .- vec(ch0_h))) == 0.0f0
            @test maximum(abs.(Array(S_ver_gpu) .- vec(S0_c))) == 0.0f0
            ot_ver_got = reshape(Float64.(Array(ot_ver_gpu)), 128, 48, Tc)
            err_ver = max(maximum(abs.(ot_ver_got .- ot_ref)), maximum(abs.(reshape(Float64.(Array(ca_ver_gpu)), 10240, Tc) .- ca_ref)))

            # Now commit pick = 2 (steps 0, 1, 2 -> Tc = 3)
            _dispatch_sync!(queue, enc -> begin
                set_pso!(enc, pipes.dn_commit_state)
                set_buf!(enc, S_ver_gpu, 1); set_buf!(enc, kr_gpu, 2); set_buf!(enc, dv_stack, 3)
                set_buf!(enc, dec_gpu, 4); set_buf!(enc, ch_stack, 5); set_buf!(enc, ch_dst_gpu, 6)
                _set_u32!(enc, pick_u, 1, 7)
                dispatch_tg!(enc, 4, 48, 128, 1)
            end)
            S_com_got  = reshape(Float64.(Array(S_ver_gpu)), 128, 128, 48)
            ch_com_got = reshape(Float64.(Array(ch_dst_gpu)), 10240, 3)

            # CPU reference for conv_hist after 3 steps (pick = 2)
            ch_p2_ref = Float64.(copy(ch0_h))
            for t in 1:3
                qv = Float64.(qkvz_c[1:10240, t])
                ch_p2_ref[:, 1] .= ch_p2_ref[:, 2]
                ch_p2_ref[:, 2] .= ch_p2_ref[:, 3]
                ch_p2_ref[:, 3] .= qv
            end
            err_commit = max(err_ver, maximum(abs.(S_com_got .- S_pick2_ref)), maximum(abs.(ch_com_got .- ch_p2_ref)))
            @test err_commit < 5e-6
            record_result!(results, "dn_verify_k_plus_commit_state", err_commit, (time() - t0) * 1000.0)
        end
    end

    @printf("\n[METAL-UNIT-TEST] ALL KERNEL TESTS PASSED in %.2f s!\n", time() - t_suite)
    return results
end

run_all_tests()
