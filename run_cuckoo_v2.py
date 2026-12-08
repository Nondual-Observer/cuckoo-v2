#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_cuckoo_v2.py
================================================================================
Unified CLI launcher for Cuckoo v2 (Qwen3.8-27B) across all three backends:
  1. `julia` : Pure Julia + Apple Metal (`engine/julia_metal/`, recommended on macOS
               Apple Silicon; uses native `Metal.jl` directly, does NOT require MLX).
  2. `mlx`   : Python + Apple MLX (`engine/metal_mlx/`, macOS Apple Silicon).
  3. `cuda`  : Python + NVIDIA CUDA / Triton (`engine/cuda_triton/`, Linux NVIDIA GPU).

Examples:
  # Self-check CLI, chat template, backend selector, and SPH header reader on CPU:
  python3 run_cuckoo_v2.py --self-gate

  # Apple Silicon via Pure Julia + Metal (fastest, 256K CAT(0) v2 + MTP):
  python3 run_cuckoo_v2.py --backend julia \
    --sph ./weights/Qwen38_27B_v35_148G_SGNE49.sph \
    --mtp ./weights/MTP_Qwen38_27B_v35_S255_FP16.sph \
    --tokenizer ./weights/tokenizer.json \
    --prompt "Compute 17 * 23 and explain briefly."

  # Apple Silicon via Python + MLX:
  python3 run_cuckoo_v2.py --backend mlx \
    --sph ./weights/Qwen38_27B_v35_148G_SGNE49.sph \
    --mtp ./weights/MTP_Qwen38_27B_v35_S255_FP16.sph \
    --tokenizer ./weights/tokenizer.json \
    --kv-mode k4v4_s63 --prompt "Compute 17 * 23."

  # NVIDIA GPU via Python + CUDA / Triton:
  python3 run_cuckoo_v2.py --backend cuda \
    --sph ./weights/Qwen38_27B_v35_148G_SGNE49.sph \
    --mtp ./weights/MTP_Qwen38_27B_v35_S255_FP16.sph \
    --tokenizer ./weights/tokenizer.json \
    --kv-mode k4v4_s63 --prompt "Compute 17 * 23."

License: Cuckoo Non-Commercial Research License v1.0 (see LICENSE).
No patent license is granted for commercial use.
================================================================================
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
SPH3_MAGIC = b"SPH3V30\x00"
PROTO_PREFIX = "@J27B@"

REASONING_EFFORT_PROMPTS = {
    "xhigh": (
        "Reasoning effort is set to xhigh. Please think carefully through the task, "
        "validate key assumptions, consider plausible alternatives, and prioritize "
        "correctness, consistency, and clarity in the final answer."
    ),
    "medium": "",
    "low": (
        "Reasoning effort is set to low. Keep your thinking brief and focused, "
        "moving directly to the conclusion without unnecessary elaboration."
    ),
}


def format_qwen38_prompt(
    user_prompt: str,
    system_prompt: str = "",
    enable_thinking: bool = True,
    reasoning_effort: str = "xhigh",
) -> str:
    """Format a single user turn using the official Qwen3.8 chat template."""
    r_inst = REASONING_EFFORT_PROMPTS.get(reasoning_effort, "") if enable_thinking else ""
    parts: list[str] = []
    sys_parts = [p for p in (r_inst, system_prompt.strip()) if p]
    if sys_parts:
        parts.append("<|im_start|>system\n" + "\n\n".join(sys_parts) + "<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_prompt.strip()}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n" + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"))
    return "".join(parts)


def format_qwen38_history(
    history: list[tuple[str, str]],
    user_prompt: str,
    system_prompt: str = "",
    enable_thinking: bool = True,
    reasoning_effort: str = "xhigh",
) -> str:
    """Format a multi-turn conversation using the official Qwen3.8 chat template."""
    r_inst = REASONING_EFFORT_PROMPTS.get(reasoning_effort, "") if enable_thinking else ""
    parts: list[str] = []
    sys_parts = [p for p in (r_inst, system_prompt.strip()) if p]
    if sys_parts:
        parts.append("<|im_start|>system\n" + "\n\n".join(sys_parts) + "<|im_end|>\n")
    for u_msg, a_msg in history:
        parts.append(f"<|im_start|>user\n{u_msg.strip()}<|im_end|>\n")
        parts.append(f"<|im_start|>assistant\n{a_msg.strip()}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_prompt.strip()}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n" + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"))
    return "".join(parts)


def inspect_sph_header_stream(stream: io.BufferedIOBase) -> dict[str, Any]:
    """Read and validate the binary SPH3V30 header without loading tensor payloads."""
    magic = stream.read(8)
    if magic != SPH3_MAGIC:
        raise ValueError(f"Invalid SPH magic: expected {SPH3_MAGIC!r}, got {magic!r}")
    raw_meta = stream.read(8)
    if len(raw_meta) != 8:
        raise ValueError("Truncated SPH header prefix")
    version, hdr_len = struct.unpack("<II", raw_meta)
    if version != 3 or hdr_len <= 0 or (16 + hdr_len) % 64 != 0:
        raise ValueError(f"Invalid SPH header version={version} or unaligned hdr_len={hdr_len}")
    hdr_bytes = stream.read(hdr_len)
    if len(hdr_bytes) != hdr_len:
        raise ValueError("Truncated SPH JSON header")
    hdr = json.loads(hdr_bytes.decode("utf-8").rstrip("\x00 "))
    if "toc" not in hdr:
        raise ValueError("SPH JSON header missing 'toc'")
    return hdr


def detect_backend(
    sys_name: str | None = None,
    machine: str | None = None,
    has_julia: bool | None = None,
    has_mlx: bool | None = None,
    has_cuda: bool | None = None,
) -> str:
    """Pick the best available inference backend for the current host."""
    sys_n = (sys_name if sys_name is not None else platform.system()).lower()
    mach = (machine if machine is not None else platform.machine()).lower()

    if sys_n == "darwin" and mach in ("arm64", "aarch64"):
        jl_ok = (shutil.which("julia") is not None) if has_julia is None else has_julia
        if jl_ok:
            return "julia"
        mlx_ok = (importlib.util.find_spec("mlx") is not None) if has_mlx is None else has_mlx
        if mlx_ok:
            return "mlx"
        raise RuntimeError(
            "Apple Silicon detected, but neither `julia` nor Python `mlx` is installed. "
            "Install Julia >= 1.10 (Metal.jl) or `pip install -r requirements-mlx.txt`."
        )

    if has_cuda is None:
        cuda_ok = False
        if importlib.util.find_spec("torch") is not None:
            import torch  # type: ignore

            cuda_ok = bool(torch.cuda.is_available())
    else:
        cuda_ok = has_cuda

    if cuda_ok:
        return "cuda"

    raise RuntimeError(
        "No supported GPU backend found (expected Apple Silicon Metal via Julia/MLX or NVIDIA CUDA/Triton)."
    )


def _load_py_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Python module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _strip_think_for_history(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def run_julia_backend(args: argparse.Namespace) -> None:
    if args.mtp is None or not args.mtp.exists():
        raise FileNotFoundError(
            "Pure Julia worker (`cuckoo_27b_chat_worker.jl`) requires `--mtp ./weights/MTP_Qwen38_27B_v35_S255_FP16.sph`."
        )
    if shutil.which(args.julia_bin) is None:
        raise RuntimeError(f"Julia binary not found: {args.julia_bin}. Install Julia >= 1.10.")

    from tokenizers import Tokenizer  # type: ignore

    tok = Tokenizer.from_file(str(args.tokenizer))
    julia_dir = REPO_ROOT / "engine" / "julia_metal"
    worker = julia_dir / "cuckoo_27b_chat_worker.jl"
    cmd = [
        args.julia_bin,
        f"--project={julia_dir}",
        str(worker),
        f"--sph={args.sph.resolve()}",
        f"--mtp={args.mtp.resolve()}",
        f"--init-seq={args.init_seq}",
    ]
    print(f"[CLI] Launching Pure Julia + Metal worker: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    # Wait for ready handshake
    ready_msg: dict[str, Any] | None = None
    for line in proc.stdout:
        line_s = line.rstrip("\n")
        if line_s.startswith(PROTO_PREFIX):
            msg = json.loads(line_s[len(PROTO_PREFIX) :])
            if msg.get("type") == "ready":
                ready_msg = msg
                break
            if msg.get("type") == "error":
                proc.terminate()
                raise RuntimeError(f"Julia worker failed on startup: {msg.get('error')}")
        else:
            print(line_s, flush=True)

    if ready_msg is None:
        rc = proc.wait()
        raise RuntimeError(f"Julia worker exited prematurely with code {rc}")
    print(
        f"[CLI] Julia + Metal ready in {ready_msg.get('load_sec')}s "
        f"(warmup={ready_msg.get('warmup_sec')}s, init_seq={ready_msg.get('init_seq')})",
        flush=True,
    )

    def _run_turn(prompt_text: str) -> tuple[str, dict[str, Any]]:
        pids = tok.encode(prompt_text, add_special_tokens=False).ids
        req = {
            "cmd": "generate",
            "pids": pids,
            "max_total_gen": args.max_new,
            "draft_steps": args.draft_k,
            "temperature": args.T,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "presence_penalty": args.pp,
            "seed": args.seed,
            "cat0_sparse": (not args.no_cat0),
        }
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()

        all_ids: list[int] = []
        prev_text = ""
        done_msg: dict[str, Any] = {}
        for line in proc.stdout:
            line_s = line.rstrip("\n")
            if not line_s.startswith(PROTO_PREFIX):
                continue
            msg = json.loads(line_s[len(PROTO_PREFIX) :])
            mtype = msg.get("type")
            if mtype == "step":
                all_ids.extend(int(x) for x in msg.get("new_ids", []))
                cur_text = tok.decode(all_ids, skip_special_tokens=False)
                delta = cur_text[len(prev_text) :]
                if delta:
                    sys.stdout.write(delta)
                    sys.stdout.flush()
                    prev_text = cur_text
            elif mtype == "done":
                done_msg = msg
                final_ids = [int(x) for x in msg.get("gen_ids", all_ids)]
                final_text = tok.decode(final_ids, skip_special_tokens=False)
                delta = final_text[len(prev_text) :]
                if delta:
                    sys.stdout.write(delta)
                    sys.stdout.flush()
                    prev_text = final_text
                print("", flush=True)
                break
            elif mtype == "error":
                raise RuntimeError(f"Julia worker error: {msg.get('error')}")
        return prev_text, done_msg

    try:
        if args.interactive:
            history: list[tuple[str, str]] = []
            print("[CLI] Interactive chat started. Type /exit to quit, /clear to reset history.", flush=True)
            while True:
                try:
                    user_in = input("\nYou> ").strip()
                except EOFError:
                    break
                if not user_in:
                    continue
                if user_in in ("/exit", "/quit"):
                    break
                if user_in == "/clear":
                    history.clear()
                    print("[CLI] History cleared.", flush=True)
                    continue
                prompt_text = format_qwen38_history(
                    history,
                    user_in,
                    system_prompt=args.system,
                    enable_thinking=(not args.no_thinking),
                    reasoning_effort=args.effort,
                )
                print("Cuckoo v2> ", end="", flush=True)
                out_text, stats = _run_turn(prompt_text)
                print(
                    f"[STATS] prefill={stats.get('prefill_tokens')} tok ({stats.get('prefill_tok_s')} tok/s) | "
                    f"decode={stats.get('decode_tokens')} tok ({stats.get('decode_tok_s')} tok/s, "
                    f"accept={stats.get('mtp_accept_rate')})",
                    flush=True,
                )
                history.append((user_in, _strip_think_for_history(out_text)))
        else:
            prompt_text = (
                args.prompt
                if args.raw_prompt
                else format_qwen38_prompt(
                    args.prompt,
                    system_prompt=args.system,
                    enable_thinking=(not args.no_thinking),
                    reasoning_effort=args.effort,
                )
            )
            _, stats = _run_turn(prompt_text)
            print(
                f"[STATS] prefill={stats.get('prefill_tokens')} tok ({stats.get('prefill_tok_s')} tok/s) | "
                f"decode={stats.get('decode_tokens')} tok ({stats.get('decode_tok_s')} tok/s, "
                f"accept={stats.get('mtp_accept_rate')})",
                flush=True,
            )
    finally:
        try:
            proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
            proc.stdin.flush()
        except Exception:
            pass
        proc.wait(timeout=10)


def run_mlx_backend(args: argparse.Namespace) -> None:
    mlx_mod = _load_py_module(REPO_ROOT / "engine" / "metal_mlx" / "07_cuckoo_27b_metal_engine.py", "cuckoo27b_mlx")
    mtp_path = args.mtp if (args.mtp is not None and args.mtp.exists()) else None
    eng = mlx_mod.Cuckoo27BMetalEngine(args.sph, args.tokenizer, mtp_path)

    def _run_one(prompt_str: str, is_raw: bool) -> dict[str, Any]:
        fn = eng.generate_speculative_k1 if mtp_path is not None else eng.generate_single
        return fn(
            prompt_str,
            max_new_tokens=args.max_new,
            temperature=args.T,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=args.pp,
            seed=args.seed,
            reasoning_effort=args.effort,
            enable_thinking=(not args.no_thinking),
            raw_prompt=is_raw,
            kv_mode=args.kv_mode,
        )

    if args.interactive:
        history: list[tuple[str, str]] = []
        print("[CLI] Interactive MLX chat started. Type /exit to quit, /clear to reset history.", flush=True)
        while True:
            try:
                user_in = input("\nYou> ").strip()
            except EOFError:
                break
            if not user_in:
                continue
            if user_in in ("/exit", "/quit"):
                break
            if user_in == "/clear":
                history.clear()
                print("[CLI] History cleared.", flush=True)
                continue
            fmt = format_qwen38_history(
                history,
                user_in,
                system_prompt=args.system,
                enable_thinking=(not args.no_thinking),
                reasoning_effort=args.effort,
            )
            res = _run_one(fmt, is_raw=True)
            print("\nCuckoo v2>\n" + res["output_text"], flush=True)
            print(
                f"[STATS] mode={res.get('mode')} kv={res.get('kv_mode')} ({res.get('kv_gib')} GiB) | "
                f"decode={res.get('decode_tok_s')} tok/s | peak={res.get('peak_gib')} GiB",
                flush=True,
            )
            history.append((user_in, _strip_think_for_history(res["output_text"])))
    else:
        fmt = (
            args.prompt
            if args.raw_prompt
            else format_qwen38_prompt(
                args.prompt,
                system_prompt=args.system,
                enable_thinking=(not args.no_thinking),
                reasoning_effort=args.effort,
            )
        )
        res = _run_one(fmt, is_raw=True)
        print(res["output_text"], flush=True)
        print(
            f"[STATS] mode={res.get('mode')} kv={res.get('kv_mode')} ({res.get('kv_gib')} GiB) | "
            f"decode={res.get('decode_tok_s')} tok/s | peak={res.get('peak_gib')} GiB",
            flush=True,
        )


def run_cuda_backend(args: argparse.Namespace) -> None:
    cuda_dir = REPO_ROOT / "engine" / "cuda_triton"
    cuda_mod = _load_py_module(cuda_dir / "04_sph3_universal_cuda_engine.py", "cuckoo27b_cuda")
    turbo_mod = _load_py_module(cuda_dir / "50_cuda_b1_cudagraph_and_wgu_turbo.py", "cuckoo27b_cuda_turbo")
    mtp_path = args.mtp if (args.mtp is not None and args.mtp.exists()) else None
    eng = cuda_mod.UniversalSph3CUDAEngine(
        args.sph,
        args.tokenizer,
        max_pos_cache=max(args.init_seq, args.max_new + 4096),
        mtp_path=mtp_path,
    )
    turbo_mod.patch_cuda_engine_fused_weights(eng, move_embed_to_gpu=True)

    def _run_one(user_text: str, task_id: str) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_jsonl = Path(tmpdir) / "out.jsonl"
            tasks = [{"task_id": task_id, "prompt": user_text, "system_prompt": args.system}]
            rows = eng.run_continuous_batch(
                tasks,
                out_jsonl=out_jsonl,
                batch_size=1,
                max_new_tokens=args.max_new,
                max_total_len=max(args.init_seq, args.max_new + 4096),
                temperature=args.T,
                presence_penalty=args.pp,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=args.seed,
                reasoning_effort=args.effort,
                enable_thinking=(not args.no_thinking),
                kv_mode=args.kv_mode,
                use_mtp=(mtp_path is not None),
                mtp_k=args.draft_k,
            )
            return rows[0]

    if args.interactive:
        turn = 0
        print("[CLI] Interactive CUDA chat started (single-turn prompt per message). Type /exit to quit.", flush=True)
        while True:
            try:
                user_in = input("\nYou> ").strip()
            except EOFError:
                break
            if not user_in:
                continue
            if user_in in ("/exit", "/quit"):
                break
            turn += 1
            res = _run_one(user_in, f"turn_{turn}")
            print("\nCuckoo v2>\n" + str(res.get("output_text", "")), flush=True)
    else:
        res = _run_one(args.prompt, "cli_prompt_0")
        print(str(res.get("output_text", "")), flush=True)


def run_self_gates() -> None:
    """Blind CPU self-gate: verifies chat template, backend routing, and SPH header parser."""
    # Gate 1: exact Qwen3.8 chat template (positive & negative thinking control)
    p_think = format_qwen38_prompt("2 + 2 = ?", enable_thinking=True, reasoning_effort="xhigh")
    assert p_think.startswith("<|im_start|>system\nReasoning effort is set to xhigh."), "Template system mismatch"
    assert p_think.endswith("<|im_start|>assistant\n<think>\n"), "Template thinking tail mismatch"

    p_nothink = format_qwen38_prompt("2 + 2 = ?", enable_thinking=False, reasoning_effort="xhigh")
    assert "<|im_start|>system" not in p_nothink, "Negative control failed: thinking prompt leaked when disabled"
    assert p_nothink.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "No-think tail mismatch"

    # Gate 2: backend routing matrix (positive & negative platform controls)
    assert detect_backend("Darwin", "arm64", has_julia=True, has_mlx=True, has_cuda=False) == "julia"
    assert detect_backend("Darwin", "arm64", has_julia=False, has_mlx=True, has_cuda=False) == "mlx"
    assert detect_backend("Linux", "x86_64", has_julia=False, has_mlx=False, has_cuda=True) == "cuda"
    neg_raised = False
    try:
        detect_backend("Linux", "x86_64", has_julia=False, has_mlx=False, has_cuda=False)
    except RuntimeError:
        neg_raised = True
    assert neg_raised, "Negative control failed: unsupported host should raise RuntimeError"

    # Gate 3: SPH3V30 binary header parser (exact valid framing & bad-magic negative control)
    raw_json = json.dumps({"version": 3, "format": "TEST", "toc": []}).encode("utf-8")
    pad = (64 - ((16 + len(raw_json)) % 64)) % 64
    hdr_bytes = raw_json + b" " * pad
    buf = io.BytesIO(SPH3_MAGIC + struct.pack("<II", 3, len(hdr_bytes)) + hdr_bytes)
    parsed = inspect_sph_header_stream(buf)
    assert parsed["format"] == "TEST" and parsed["toc"] == [], "Valid SPH header parse failed"

    bad_raised = False
    try:
        inspect_sph_header_stream(io.BytesIO(b"GGUF\x00\x00\x00\x00" + struct.pack("<II", 3, 48) + b" " * 48))
    except ValueError:
        bad_raised = True
    assert bad_raised, "Negative control failed: non-SPH magic must raise ValueError"

    print("[SELF-GATE PASS] run_cuckoo_v2.py verified (Qwen3.8 template, backend matrix, SPH3V30 framing).", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Unified Cuckoo v2 launcher (Pure Julia + Metal, Python MLX, Python CUDA/Triton)")
    ap.add_argument("--self-gate", action="store_true", help="Run blind CPU self-verification without weights/GPU")
    ap.add_argument("--backend", choices=["auto", "julia", "mlx", "cuda"], default="auto")
    ap.add_argument("--sph", type=Path, default=Path("./weights/Qwen38_27B_v35_148G_SGNE49.sph"))
    ap.add_argument("--mtp", type=Path, default=Path("./weights/MTP_Qwen38_27B_v35_S255_FP16.sph"))
    ap.add_argument("--no-mtp", action="store_true", help="Disable MTP speculative accelerator (mlx/cuda)")
    ap.add_argument("--tokenizer", type=Path, default=Path("./weights/tokenizer.json"))
    ap.add_argument("--prompt", type=str, default="Compute 17 * 23 and put the final answer in \\boxed{}.")
    ap.add_argument("--system", type=str, default="")
    ap.add_argument("--interactive", action="store_true", help="Run interactive multi-turn CLI session")
    ap.add_argument("--raw-prompt", action="store_true", help="Send --prompt verbatim without chat template")
    ap.add_argument("--no-thinking", action="store_true", help="Disable <think> reasoning block")
    ap.add_argument("--effort", choices=["xhigh", "medium", "low"], default="xhigh")
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--init-seq", type=int, default=16384, help="Initial KV capacity (Julia auto-expands up to 262144)")
    ap.add_argument("--kv-mode", choices=["k4v4_s63", "k8v4_s63", "dense"], default="k4v4_s63")
    ap.add_argument("--draft-k", type=int, default=2, choices=[1, 2, 3], help="MTP speculative draft steps")
    ap.add_argument("--no-cat0", action="store_true", help="Disable CAT(0) v2 sparse indexing (Julia)")
    ap.add_argument("--T", type=float, default=1.0, help="Sampling temperature (official Qwen3.8 passport: 1.0)")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--pp", type=float, default=0.0, help="Presence penalty (official Qwen3.8 passport: 0.0)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--julia-bin", type=str, default="julia")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.self_gate:
        run_self_gates()
        return

    if args.no_mtp:
        args.mtp = None

    if not args.sph.exists():
        raise FileNotFoundError(f"Main weights file not found: {args.sph}")
    if not args.tokenizer.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {args.tokenizer}")

    with args.sph.open("rb") as f:
        hdr = inspect_sph_header_stream(f)
    print(
        f"[CLI] Loaded SPH header: format={hdr.get('format')} quant={hdr.get('quant_mode')} "
        f"toc={len(hdr.get('toc', []))} tensors",
        flush=True,
    )

    backend = detect_backend() if args.backend == "auto" else args.backend
    print(f"[CLI] Selected backend: {backend}", flush=True)
    if backend == "julia":
        run_julia_backend(args)
    elif backend == "mlx":
        run_mlx_backend(args)
    elif backend == "cuda":
        run_cuda_backend(args)
    else:
        raise ValueError(f"Unknown backend: {backend}")


if __name__ == "__main__":
    main()
