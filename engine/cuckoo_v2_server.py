#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cuckoo_v2_server.py
================================================================================
Standalone local OpenAI-compatible and Ollama-compatible HTTP API server for
Cuckoo v2 (Qwen3.8-27B, 14.8 GiB .sph v3).

Connect Goose Desktop, Open WebUI, Continue, Cherry Studio, or any OpenAI /
Ollama client directly to the native zero-unpack Cuckoo v2 runtime:
  - Julia + Apple Metal (`cuckoo_27b_chat_worker.jl` + custom MSL kernels): fastest Mac runtime
    (~25+ tok/s, CAT(0) 256K 4-bit KV, MTP K=2, live step streaming + abort).
  - Python + Apple MLX (`07_cuckoo_27b_metal_engine.py` + `49_turbo_v5`): zero-
    install Metal fallback on Apple Silicon.

Endpoints:
  GET  /health               -> health, runtime diagnostics, and model info
  GET  /v1/models            -> OpenAI model list
  POST /v1/chat/completions  -> OpenAI chat completions (JSON and live SSE stream)
  GET  /api/tags             -> Ollama model list
  POST /api/chat             -> Ollama chat API (JSON and NDJSON stream)
  POST /api/generate         -> Ollama generate API (JSON and NDJSON stream)

License: Cuckoo Non-Commercial Research License v1.0 (see LICENSE).
No patent license is granted for commercial use.
================================================================================
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import importlib.util
import json
import os
import platform
import queue
import re
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
PROTO_PREFIX = "@J27B@"
_MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024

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

_QWEN38_TOOLS_INSTRUCTIONS = (
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
)


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader, f"Unable to load module: {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") in ("text", "input_text", "output_text") or "text" in item:
                    parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return "" if content is None else str(content)


def _normalize_tool_choice(tool_choice: Any) -> tuple[str, str | None]:
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        tc = tool_choice.strip().lower()
        return (tc, None) if tc in ("none", "auto", "required") else ("auto", None)
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            return "function", str(fn["name"])
        if tool_choice.get("name"):
            return "function", str(tool_choice["name"])
    return "auto", None


def _format_tool_arg_value(val: Any) -> str:
    if isinstance(val, (dict, list)):
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, bool):
        return "true" if val else "false"
    if val is None:
        return "null"
    return str(val)


def format_qwen38_messages(
    messages: list[dict[str, Any]],
    enable_thinking: bool = True,
    reasoning_effort: str = "medium",
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
) -> str:
    """Exact Qwen3.8 chat_template.jinja formatter supporting tools, tool_calls, and reasoning_effort."""
    if not messages:
        return "<|im_start|>assistant\n" + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")

    r_inst = REASONING_EFFORT_PROMPTS.get(reasoning_effort, "") if enable_thinking else ""
    tc_mode, forced_fn = _normalize_tool_choice(tool_choice)
    active_tools: list[dict[str, Any]] = []
    if tools and isinstance(tools, list) and tc_mode != "none":
        active_tools = [t for t in tools if isinstance(t, dict)]
        if tc_mode == "function" and forced_fn:
            matched = [
                t for t in active_tools
                if ((t.get("function") or {}).get("name") == forced_fn) or (t.get("name") == forced_fn)
            ]
            if matched:
                active_tools = matched

    norm_msgs: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m, dict):
            role = str(m.get("role", "user")).strip() or "user"
            if role == "developer":
                role = "system"
            norm_msgs.append({**m, "role": role})

    parts: list[str] = []
    first_is_sys = bool(norm_msgs and norm_msgs[0]["role"] == "system")
    first_sys_text = _extract_message_text(norm_msgs[0].get("content", "")).strip() if first_is_sys else ""

    if active_tools:
        parts.append("<|im_start|>system\n")
        if r_inst:
            parts.append(r_inst + "\n\n")
        parts.append("# Tools\n\nYou have access to the following functions:\n\n<tools>")
        for tool in active_tools:
            parts.append("\n" + json.dumps(tool, ensure_ascii=False))
        parts.append("\n</tools>")
        parts.append(_QWEN38_TOOLS_INSTRUCTIONS)
        if tc_mode == "function" and forced_fn:
            parts.append(f"\n\nYou MUST call the function `{forced_fn}` using the XML `<tool_call>` format above.")
        elif tc_mode == "required":
            parts.append("\n\nYou MUST call one of the provided functions using the XML `<tool_call>` format above.")
        if first_sys_text:
            parts.append("\n\n" + first_sys_text)
        parts.append("<|im_end|>\n")
    else:
        sys_parts = [p for p in (r_inst, first_sys_text) if p]
        if sys_parts:
            parts.append("<|im_start|>system\n" + "\n\n".join(sys_parts) + "<|im_end|>\n")

    last_query_index = -1
    for idx in range(len(norm_msgs) - 1, -1, -1):
        m = norm_msgs[idx]
        if m["role"] == "user":
            c_trim = _extract_message_text(m.get("content", "")).strip()
            if not (c_trim.startswith("<tool_response>") and c_trim.endswith("</tool_response>")):
                last_query_index = idx
                break

    n_msgs = len(norm_msgs)
    for idx, msg in enumerate(norm_msgs):
        role = msg["role"]
        content = _extract_message_text(msg.get("content", "")).strip()
        if role == "system":
            if idx == 0:
                continue
            if content:
                parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        elif role == "user":
            parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            reasoning_content = ""
            if isinstance(msg.get("reasoning_content"), str):
                reasoning_content = msg["reasoning_content"]
            elif "</think>" in content:
                reasoning_content = content.split("</think>", 1)[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                content = content.split("</think>", 1)[-1].lstrip("\n")
            reasoning_content = reasoning_content.strip()
            if idx > last_query_index and last_query_index != -1:
                parts.append(f"<|im_start|>assistant\n<think>\n{reasoning_content}\n</think>\n\n{content}")
            else:
                parts.append(f"<|im_start|>assistant\n{content}")
            tcalls = msg.get("tool_calls")
            if isinstance(tcalls, list) and tcalls:
                for tc_i, tc in enumerate(tcalls):
                    if not isinstance(tc, dict):
                        continue
                    fn_obj = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    fn_name = str(fn_obj.get("name", "")).strip()
                    if not fn_name:
                        continue
                    prefix = ("\n\n" if content.strip() else "") if tc_i == 0 else "\n"
                    parts.append(f"{prefix}<tool_call>\n<function={fn_name}>\n")
                    raw_args = fn_obj.get("arguments")
                    args_dict: dict[str, Any] = {}
                    if isinstance(raw_args, dict):
                        args_dict = raw_args
                    elif isinstance(raw_args, str) and raw_args.strip():
                        try:
                            parsed_a = json.loads(raw_args)
                            if isinstance(parsed_a, dict):
                                args_dict = parsed_a
                        except Exception:
                            pass
                    for ak, av in args_dict.items():
                        parts.append(f"<parameter={ak}>\n{_format_tool_arg_value(av)}\n</parameter>\n")
                    parts.append("</function>\n</tool_call>")
            parts.append("<|im_end|>\n")
        elif role == "tool":
            if idx == 0 or norm_msgs[idx - 1]["role"] != "tool":
                parts.append("<|im_start|>user")
            parts.append(f"\n<tool_response>\n{content}\n</tool_response>")
            if idx == n_msgs - 1 or norm_msgs[idx + 1]["role"] != "tool":
                parts.append("<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    parts.append("<|im_start|>assistant\n" + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"))
    return "".join(parts)


_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_XML_FUNC_RE = re.compile(r"<function\s*=\s*([^>\s]+)\s*>(.*?)</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter\s*=\s*([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL)


def _build_tool_schema_map(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    smap: dict[str, dict[str, Any]] = {}
    if not isinstance(tools, list):
        return smap
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        params = fn.get("parameters")
        if isinstance(name, str) and name:
            props = params.get("properties") if isinstance(params, dict) else {}
            smap[name] = props if isinstance(props, dict) else {}
    return smap


def _extract_schema_types(prop_schema: dict[str, Any] | None) -> set[str]:
    if not isinstance(prop_schema, dict):
        return set()
    types: set[str] = set()
    t = prop_schema.get("type")
    if isinstance(t, str):
        types.add(t.lower())
    elif isinstance(t, list):
        types.update(str(x).lower() for x in t)
    for k in ("anyOf", "oneOf"):
        opts = prop_schema.get(k)
        if isinstance(opts, list):
            for o in opts:
                if isinstance(o, dict) and isinstance(o.get("type"), str):
                    types.add(o["type"].lower())
    return types


def _coerce_param_value(raw_val: str, prop_schema: dict[str, Any] | None) -> Any:
    val = raw_val
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]

    s = val.strip()
    types = _extract_schema_types(prop_schema)
    if "null" in types and s.lower() in ("null", "none", ""):
        return None
    if "boolean" in types:
        sl = s.lower()
        if sl in ("true", "1", "yes"):
            return True
        if sl in ("false", "0", "no"):
            return False
    if "integer" in types:
        try:
            return int(s)
        except ValueError:
            try:
                f = float(s)
                if f.is_integer():
                    return int(f)
            except ValueError:
                pass
    if "number" in types:
        try:
            f = float(s)
            return int(f) if (f.is_integer() and "." not in s and "e" not in s.lower()) else f
        except ValueError:
            pass
    if "array" in types or "object" in types:
        try:
            parsed = json.loads(s)
            if ("array" in types and isinstance(parsed, list)) or ("object" in types and isinstance(parsed, dict)):
                return parsed
        except Exception:
            pass
    if "string" in types:
        return val
    if not types and s:
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.loads(s)
            except Exception:
                return val
        if s.lower() == "true":
            return True
        if s.lower() == "false":
            return False
        if s.lower() == "null":
            return None
    return val


def parse_tool_calls(
    text: str,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
) -> tuple[str, list[dict[str, Any]]]:
    tc_mode, _ = _normalize_tool_choice(tool_choice)
    if tc_mode == "none" or "<tool_call>" not in text:
        return text.strip(), []

    schema_map = _build_tool_schema_map(tools)
    parsed_calls: list[dict[str, Any]] = []
    matched_spans: list[tuple[int, int]] = []

    for m in _TOOL_CALL_BLOCK_RE.finditer(text):
        inner = m.group(1).strip()
        block_calls: list[tuple[str, dict[str, Any]]] = []
        xml_funcs = list(_XML_FUNC_RE.finditer(inner))
        if xml_funcs:
            for fm in xml_funcs:
                fn_name = fm.group(1).strip()
                fn_body = fm.group(2)
                props = schema_map.get(fn_name, {})
                args_dict: dict[str, Any] = {}
                for pm in _XML_PARAM_RE.finditer(fn_body):
                    p_key = pm.group(1).strip()
                    args_dict[p_key] = _coerce_param_value(pm.group(2), props.get(p_key))
                block_calls.append((fn_name, args_dict))
        else:
            try:
                obj = json.loads(inner)
                objs = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
                for item in objs:
                    if not isinstance(item, dict) or not item.get("name"):
                        continue
                    fn_name = str(item["name"]).strip()
                    raw_a = item.get("arguments", {})
                    if isinstance(raw_a, str):
                        try:
                            raw_a = json.loads(raw_a)
                        except Exception:
                            raw_a = {}
                    args_dict = raw_a if isinstance(raw_a, dict) else {}
                    props = schema_map.get(fn_name, {})
                    typed_args = {
                        ak: (_coerce_param_value(av, props.get(ak)) if isinstance(av, str) and ak in props else av)
                        for ak, av in args_dict.items()
                    }
                    block_calls.append((fn_name, typed_args))
            except Exception:
                pass
        if block_calls:
            matched_spans.append(m.span())
            for fn_name, args_dict in block_calls:
                parsed_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
                })

    if not parsed_calls:
        return text.strip(), []

    out_parts: list[str] = []
    cur = 0
    for s0, s1 in matched_spans:
        if s0 > cur:
            out_parts.append(text[cur:s0])
        cur = s1
    if cur < len(text):
        out_parts.append(text[cur:])
    return "".join(out_parts).strip(), parsed_calls


def _split_think(text: str) -> tuple[str, str]:
    marker = "</think>"
    if marker in text:
        think_part, ans_part = text.split(marker, 1)
        return think_part.replace("<think>", "").strip(), ans_part.strip()
    return "", text.strip()


def _normalize_stop(stop_val: Any) -> list[str]:
    if not stop_val:
        return []
    if isinstance(stop_val, str):
        return [stop_val] if stop_val else []
    if isinstance(stop_val, list):
        return [str(s) for s in stop_val if isinstance(s, str) and s]
    return []


class _LiveThinkSplitter:
    """Splits token deltas into `(reasoning_delta, content_delta)` and buffers `<tool_call>` blocks."""

    _CLOSE = "</think>"
    _TC_OPEN = "<tool_call>"

    def __init__(self, enable_thinking: bool, include_thinking: bool, parse_tools: bool = False):
        self.enable_thinking = bool(enable_thinking)
        self.include_thinking = bool(include_thinking)
        self.parse_tools = bool(parse_tools)
        self.in_think = bool(enable_thinking)
        self.in_tool_call = False
        self.buf = ""
        self.tool_raw_buf = ""
        self._opened_emitted = False

    def _feed_answer(self, txt: str) -> list[tuple[str, str]]:
        if not txt:
            return []
        if not self.parse_tools:
            return [("", txt)]
        if self.in_tool_call:
            self.tool_raw_buf += txt
            return []
        self.buf += txt
        idx = self.buf.find(self._TC_OPEN)
        if idx != -1:
            before = self.buf[:idx].rstrip()
            self.tool_raw_buf = self.buf[idx:]
            self.buf = ""
            self.in_tool_call = True
            return [("", before)] if before else []
        keep = len(self._TC_OPEN) - 1
        if len(self.buf) > keep:
            emit = self.buf[:-keep]
            self.buf = self.buf[-keep:]
            return [("", emit)]
        return []

    def feed(self, delta: str) -> list[tuple[str, str]]:
        if not delta:
            return []
        if not self.in_think:
            return self._feed_answer(delta)
        self.buf += delta
        out: list[tuple[str, str]] = []
        idx = self.buf.find(self._CLOSE)
        if idx != -1:
            r_part = self.buf[:idx]
            a_part = self.buf[idx + len(self._CLOSE):].lstrip("\n")
            self.buf = ""
            self.in_think = False
            if r_part:
                if self.include_thinking:
                    prefix = "<think>\n" if not self._opened_emitted else ""
                    self._opened_emitted = True
                    out.append((r_part, f"{prefix}{r_part}\n</think>\n\n"))
                else:
                    out.append((r_part, ""))
            elif self.include_thinking and self._opened_emitted:
                out.append(("", "\n</think>\n\n"))
            if a_part:
                out.extend(self._feed_answer(a_part))
            return out
        keep = len(self._CLOSE) - 1
        if len(self.buf) > keep:
            emit = self.buf[:-keep]
            self.buf = self.buf[-keep:]
            if self.include_thinking:
                prefix = "<think>\n" if not self._opened_emitted else ""
                self._opened_emitted = True
                out.append((emit, f"{prefix}{emit}"))
            else:
                out.append((emit, ""))
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        rem = self.buf
        self.buf = ""
        if self.in_think:
            if self.include_thinking:
                prefix = "<think>\n" if not self._opened_emitted else ""
                self._opened_emitted = True
                return [(rem, f"{prefix}{rem}")]
            return [(rem, "")]
        if self.in_tool_call:
            self.tool_raw_buf += rem
            return []
        return [("", rem)]


class _IncrementalBPEDecoder:
    """O(1) per-token UTF-8-safe incremental BPE decoder."""

    def __init__(self, tok: Any, anchor_tokens: int = 8) -> None:
        self._tok = tok
        self._anchor_n = max(1, int(anchor_tokens))
        self._all_ids: list[int] = []
        self._emitted_idx = 0
        self._emitted_parts: list[str] = []

    def push(self, new_ids: list[int]) -> str:
        if not new_ids:
            return ""
        self._all_ids.extend(new_ids)
        start = max(0, self._emitted_idx - self._anchor_n)
        prefix = self._tok.decode(self._all_ids[start:self._emitted_idx], skip_special_tokens=False)
        full = self._tok.decode(self._all_ids[start:], skip_special_tokens=False)
        delta = (
            full[len(prefix):]
            if full.startswith(prefix)
            else self._tok.decode(self._all_ids[self._emitted_idx:], skip_special_tokens=False)
        )
        if delta.endswith("\ufffd"):
            return ""
        self._emitted_idx = len(self._all_ids)
        if delta:
            self._emitted_parts.append(delta)
        return delta

    def flush(self, final_ids: list[int] | None = None) -> tuple[str, str]:
        if final_ids is not None and len(final_ids) > len(self._all_ids):
            self._all_ids = list(final_ids)
        tail = ""
        if self._emitted_idx < len(self._all_ids):
            start = max(0, self._emitted_idx - self._anchor_n)
            prefix = self._tok.decode(self._all_ids[start:self._emitted_idx], skip_special_tokens=False)
            full = self._tok.decode(self._all_ids[start:], skip_special_tokens=False)
            tail = (
                full[len(prefix):]
                if full.startswith(prefix)
                else self._tok.decode(self._all_ids[self._emitted_idx:], skip_special_tokens=False)
            )
            self._emitted_idx = len(self._all_ids)
            if tail:
                self._emitted_parts.append(tail)
        return tail, "".join(self._emitted_parts)


class CuckooV2RuntimeBridge:
    """Serialized single-worker bridge for Cuckoo v2 (Julia + Metal/MSL or Python MLX + Turbo v5)."""

    def __init__(
        self,
        sph_path: Path,
        tokenizer_path: Path,
        backend: str = "auto",
        mtp_sph_path: Path | None = None,
        draft_steps: int = 2,
        init_seq: int = 16384,
        max_context: int = 65536,
        model_id: str = "cuckoo-v2-27b",
        kv_mode: str = "k4v4_s63",
        default_effort: str = "medium",
        cat0_sparse: bool = True,
        julia_bin: str = "julia",
    ):
        from tokenizers import Tokenizer  # type: ignore

        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.model_id = model_id
        self.draft_steps = int(draft_steps)
        self.init_seq = int(init_seq)
        self.max_context = int(max_context)
        self.kv_mode = str(kv_mode)
        self.default_effort = str(default_effort)
        self.cat0_sparse = bool(cat0_sparse)
        self._sys_prefix_cache: tuple[str, list[int]] | None = None
        self._save_prefix_cache: tuple[str, list[int]] | None = None
        self._jobs: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self._init_err: BaseException | None = None
        self.proc: subprocess.Popen[str] | None = None
        self.engine = None
        self.diag: dict[str, Any] = {}

        if backend == "auto":
            has_julia = (shutil.which(julia_bin) is not None) and (mtp_sph_path is not None)
            if has_julia:
                try:
                    jl_chk = subprocess.run(
                        [julia_bin, "-e", "using JSON, Metal"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=15,
                    )
                    if jl_chk.returncode == 0:
                        backend = "julia"
                    else:
                        backend = "mlx"
                except Exception:
                    backend = "mlx"
            else:
                backend = "mlx"
        self.backend = backend

        def _worker() -> None:
            try:
                if self.backend == "julia":
                    assert mtp_sph_path is not None, "Julia worker requires --mtp-sph"
                    julia_dir = HERE / "julia_metal"
                    worker_jl = julia_dir / "cuckoo_27b_chat_worker.jl"
                    cmd = [julia_bin]
                    if (julia_dir / "Manifest.toml").exists():
                        cmd.append(f"--project={julia_dir}")
                    cmd.extend([
                        str(worker_jl),
                        f"--sph={sph_path.resolve()}",
                        f"--mtp={mtp_sph_path.resolve()}",
                        f"--init-seq={self.init_seq}",
                    ])
                    print(f"[CUCKOO-V2-SERVER] Launching Julia + Metal worker: {' '.join(cmd)}", flush=True)
                    self.proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=sys.stderr,
                        text=True,
                        bufsize=1,
                    )
                    assert self.proc.stdout is not None
                    ready_msg = None
                    for line in self.proc.stdout:
                        line_s = line.rstrip("\n")
                        if line_s.startswith(PROTO_PREFIX):
                            msg = json.loads(line_s[len(PROTO_PREFIX):])
                            if msg.get("type") == "ready":
                                ready_msg = msg
                                break
                            if msg.get("type") == "error":
                                raise RuntimeError(f"Julia worker failed on startup: {msg.get('error')}")
                        else:
                            print(line_s, flush=True)
                    if ready_msg is None:
                        rc = self.proc.wait()
                        raise RuntimeError(f"Julia worker exited prematurely with code {rc}")
                    self.diag = {
                        "platform": sys.platform,
                        "backend": "julia_metal",
                        "load_sec": ready_msg.get("load_sec"),
                        "warmup_sec": ready_msg.get("warmup_sec"),
                        "init_seq": ready_msg.get("init_seq"),
                        "draft_steps": self.draft_steps,
                        "cat0_sparse": self.cat0_sparse,
                    }
                else:
                    mlx_dir = HERE / "metal_mlx"
                    mlx_mod = _load_mod(mlx_dir / "07_cuckoo_27b_metal_engine.py", "cuckoo27b_srv_mlx")
                    self.engine = mlx_mod.Cuckoo27BMetalEngine(sph_path, tokenizer_path, mtp_path=mtp_sph_path)
                    turbo_p = mlx_dir / "49_cuckoo_27b_metal_turbo_v5.py"
                    if turbo_p.exists():
                        turbo_mod = _load_mod(turbo_p, "cuckoo27b_srv_turbo5")
                        turbo_mod.patch_metal_engine_turbo_v5(self.engine)
                    self.diag = {
                        "platform": sys.platform,
                        "backend": "mlx_turbo_v5",
                        "mtp_enabled": self.engine.mtp is not None,
                        "kv_mode": self.kv_mode,
                        "max_context": self.max_context,
                    }
            except BaseException as exc:
                self._init_err = exc
                self._ready.set()
                return
            self._ready.set()

            while True:
                item = self._jobs.get()
                if item is None:
                    break
                kwargs, res_box, done_ev = item
                cancel_ev = kwargs.get("cancel_event")
                if cancel_ev is not None and cancel_ev.is_set():
                    res_box["err"] = InterruptedError("Request cancelled before start.")
                    done_ev.set()
                    continue
                try:
                    res_box["out"] = self._generate_impl(**kwargs)
                except BaseException as exc:
                    res_box["err"] = exc
                    gc.collect()
                    if self.backend == "mlx":
                        try:
                            import mlx.core as mx
                            mx.clear_cache()
                        except Exception:
                            pass
                finally:
                    done_ev.set()

        self._thread = threading.Thread(target=_worker, name="cuckoo-v2-worker", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._init_err is not None:
            raise self._init_err

    @property
    def mtp_enabled(self) -> bool:
        return True if self.backend == "julia" else (getattr(self.engine, "mtp", None) is not None)

    def format_messages(
        self,
        messages: list[dict[str, Any]],
        enable_thinking: bool = True,
        reasoning_effort: str = "medium",
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> str:
        return format_qwen38_messages(
            messages,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            tools=tools,
            tool_choice=tool_choice,
        )

    def format_prompt(self, prompt: str, enable_thinking: bool = True, reasoning_effort: str = "medium") -> str:
        return format_qwen38_messages(
            [{"role": "user", "content": prompt.strip()}],
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )

    def _infer_prefix_hint_len(self, prompt_formatted: str, pids: list[int]) -> int:
        marker = "<|im_end|>\n"
        if not prompt_formatted.startswith("<|im_start|>system\n"):
            return 0
        idx = prompt_formatted.find(marker)
        if idx == -1:
            return 0
        sys_str = prompt_formatted[: idx + len(marker)]
        cached = self._sys_prefix_cache
        if cached is not None and cached[0] == sys_str:
            sys_pids = cached[1]
        else:
            sys_pids = self.tok.encode(sys_str, add_special_tokens=False).ids
            self._sys_prefix_cache = (sys_str, sys_pids)
        if len(sys_pids) >= 1024 and len(sys_pids) < len(pids) and pids[: len(sys_pids)] == sys_pids:
            return len(sys_pids)
        return 0

    def _infer_save_prefix_len(self, prompt_formatted: str, pids: list[int]) -> int:
        tail_marker = "<|im_start|>assistant\n"
        idx = prompt_formatted.rfind(tail_marker)
        if idx == -1:
            return 0
        save_str = prompt_formatted[: idx + len(tail_marker)]
        cached = self._save_prefix_cache
        if cached is not None and cached[0] == save_str:
            save_pids = cached[1]
        else:
            save_pids = self.tok.encode(save_str, add_special_tokens=False).ids
            self._save_prefix_cache = (save_str, save_pids)
        if len(save_pids) >= 1024 and len(save_pids) < len(pids) and pids[: len(save_pids)] == save_pids:
            return len(save_pids)
        return 0

    def _generate_impl(
        self,
        prompt_formatted: str,
        max_tokens: int,
        temperature: float,
        presence_penalty: float,
        top_p: float,
        top_k: int,
        seed: int,
        stop: list[str] | None = None,
        on_token: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
        is_utility: bool = False,
    ) -> dict[str, Any]:
        if self.backend == "julia":
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            pids = self.tok.encode(prompt_formatted, add_special_tokens=False).ids
            prefix_hint_len = 0 if is_utility else self._infer_prefix_hint_len(prompt_formatted, pids)
            save_prefix_len = 0 if is_utility else self._infer_save_prefix_len(prompt_formatted, pids)
            max_gen = min(int(max_tokens), max(64, self.max_context - len(pids) - 32))
            abort_path = Path(tempfile.gettempdir()) / f"cuckoo27b_abort_{uuid.uuid4().hex}.flag"
            stop_mon_ev = threading.Event()

            def _watch_cancel() -> None:
                while not stop_mon_ev.wait(0.05):
                    if cancel_event is not None and cancel_event.is_set():
                        try:
                            abort_path.write_text("1", encoding="utf-8")
                        except Exception:
                            pass
                        break

            watcher = threading.Thread(target=_watch_cancel, daemon=True)
            watcher.start()
            inc = _IncrementalBPEDecoder(self.tok)
            emitted_buf = ""
            stop_reason = None
            hit_eos = False
            done_msg: dict[str, Any] = {}
            t_start = time.perf_counter()

            try:
                req = {
                    "cmd": "generate",
                    "pids": pids,
                    "max_total_gen": max_gen,
                    "draft_steps": self.draft_steps,
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "top_k": int(top_k),
                    "presence_penalty": float(presence_penalty),
                    "seed": int(seed),
                    "cat0_sparse": self.cat0_sparse,
                    "prefix_hint_len": prefix_hint_len,
                    "save_prefix_len": save_prefix_len,
                    "is_utility": bool(is_utility),
                    "abort_file": str(abort_path),
                }
                self.proc.stdin.write(json.dumps(req) + "\n")
                self.proc.stdin.flush()

                for line in self.proc.stdout:
                    line_s = line.rstrip("\n")
                    if not line_s.startswith(PROTO_PREFIX):
                        continue
                    msg = json.loads(line_s[len(PROTO_PREFIX):])
                    mtype = msg.get("type")
                    if mtype == "step":
                        delta = inc.push([int(x) for x in msg.get("new_ids", [])])
                        if delta:
                            if stop:
                                emitted_buf += delta
                                matched = False
                                for s_tok in stop:
                                    idx = emitted_buf.find(s_tok)
                                    if idx != -1:
                                        matched = True
                                        stop_reason = "stop"
                                        emitted_buf = emitted_buf[:idx]
                                        try:
                                            abort_path.write_text("1", encoding="utf-8")
                                        except Exception:
                                            pass
                                        break
                                if not matched and on_token is not None:
                                    on_token(delta)
                            elif on_token is not None:
                                on_token(delta)
                    elif mtype == "done":
                        done_msg = msg
                        hit_eos = bool(msg.get("hit_eos", False))
                        final_ids = [int(x) for x in msg.get("gen_ids", [])] or None
                        tail, full_text = inc.flush(final_ids)
                        if stop and tail:
                            emitted_buf += tail
                        elif tail and on_token is not None and stop_reason is None:
                            on_token(tail)
                        if stop:
                            for s_tok in stop:
                                idx = full_text.find(s_tok)
                                if idx != -1:
                                    full_text = full_text[:idx]
                                    stop_reason = "stop"
                        break
                    elif mtype == "error":
                        raise RuntimeError(f"Julia worker error: {msg.get('error')}")
                else:
                    rc = self.proc.poll()
                    raise RuntimeError(f"Julia worker exited unexpectedly mid-generation (returncode={rc})")
            finally:
                stop_mon_ev.set()
                watcher.join(timeout=1.0)
                if abort_path.exists():
                    try:
                        abort_path.unlink()
                    except Exception:
                        pass

            if stop_reason is None:
                if done_msg.get("aborted"):
                    stop_reason = "cancelled"
                elif hit_eos:
                    stop_reason = "stop"
                else:
                    stop_reason = "length"
            dec_toks = int(done_msg.get("decode_tokens", 0))
            pc_hit = bool(done_msg.get("prefix_cache_hit", False))
            pc_toks = int(done_msg.get("prefix_cached_tokens", 0))
            pf_s = float(done_msg.get("prefill_s", 0.0))
            dec_tps = float(done_msg.get("decode_tok_s", 0.0))
            print(
                f"[CUCKOO-V2] prompt={len(pids)} tok (pc_hit={pc_hit}, cached={pc_toks}, prefill={pf_s:.2f}s) | "
                f"gen={dec_toks + 1} tok | decode={dec_tps:.2f} tok/s",
                flush=True,
            )
            return {
                "text": full_text,
                "total_tokens": len(done_msg.get("gen_ids", [])) or (dec_toks + 1),
                "prefill_s": pf_s,
                "decode_s": float(done_msg.get("decode_s", max(time.perf_counter() - t_start, 1e-6))),
                "decode_tok_s": dec_tps,
                "prefix_cache_hit": pc_hit,
                "prefix_cached_tokens": pc_toks,
                "closed_think": ("</think>" in full_text),
                "hit_eos": hit_eos,
                "stop_reason": stop_reason,
                "mtp_enabled": True,
                "kv_mode": "k4v4_cat0",
            }

        assert self.engine is not None
        fn = self.engine.generate_speculative_k1 if self.engine.mtp is not None else self.engine.generate_single
        res = fn(
            prompt_formatted,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            presence_penalty=float(presence_penalty),
            seed=int(seed),
            raw_prompt=True,
            kv_mode=self.kv_mode,
        )
        txt = str(res.get("output_text", ""))
        stop_reason = None
        if stop:
            for s_tok in stop:
                idx = txt.find(s_tok)
                if idx != -1:
                    txt = txt[:idx]
                    stop_reason = "stop"
        if on_token is not None and txt:
            on_token(txt)
        g_ids = res.get("gen_ids", [])
        hit_eos = bool(g_ids and g_ids[-1] in (248044, 248046))
        if stop_reason is None:
            stop_reason = "stop" if hit_eos else "length"
        return {
            "text": txt,
            "total_tokens": int(res.get("gen_tokens", len(g_ids))),
            "prefill_s": float(res.get("ttft_s", 0.0)),
            "decode_s": float(res.get("gen_tokens", 1) / max(float(res.get("decode_tok_s", 1.0)), 1e-6)),
            "decode_tok_s": float(res.get("decode_tok_s", 0.0)),
            "closed_think": ("</think>" in txt),
            "hit_eos": hit_eos,
            "stop_reason": stop_reason,
            "mtp_enabled": (self.engine.mtp is not None),
            "kv_mode": self.kv_mode,
        }

    def generate(self, prompt_formatted: str, **kwargs: Any) -> dict[str, Any]:
        res_box: dict[str, Any] = {}
        done_ev = threading.Event()
        self._jobs.put((dict(prompt_formatted=prompt_formatted, **kwargs), res_box, done_ev))
        done_ev.wait()
        if "err" in res_box:
            raise res_box["err"]
        return res_box["out"]

    def start_generate_async(self, prompt_formatted: str, **kwargs: Any) -> tuple[dict[str, Any], threading.Event]:
        res_box: dict[str, Any] = {}
        done_ev = threading.Event()
        self._jobs.put((dict(prompt_formatted=prompt_formatted, **kwargs), res_box, done_ev))
        return res_box, done_ev

    def shutdown(self) -> None:
        self._jobs.put(None)
        if self.proc is not None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.terminate()


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _coalesce_num(req: dict[str, Any], opts: dict[str, Any], key: str, default: float) -> float:
    v = req.get(key)
    if v is None:
        v = opts.get(key)
    return float(default if v is None else v)


def _coalesce_int(req: dict[str, Any], opts: dict[str, Any], key: str, default: int) -> int:
    v = req.get(key)
    if v is None:
        v = opts.get(key)
    return int(default if v is None else v)


def _apply_response_format_messages(messages: list[dict[str, Any]], rf: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Inject concise JSON output rules when OpenAI response_format is json_object/json_schema."""
    if not isinstance(rf, dict) or rf.get("type") not in ("json_object", "json_schema"):
        return messages
    hint = "\n\nRespond ONLY with valid JSON (no markdown code fences, no extra prose)."
    if rf.get("type") == "json_schema":
        js = rf.get("json_schema") if isinstance(rf.get("json_schema"), dict) else {}
        schema = js.get("schema") if isinstance(js.get("schema"), dict) else None
        if schema is not None:
            schema_txt = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
            if len(schema_txt) <= 4096:
                hint = f"{hint}\nJSON Schema: {schema_txt}"
    out = [dict(m) if isinstance(m, dict) else m for m in messages]
    if out and isinstance(out[0], dict) and out[0].get("role") in ("system", "developer"):
        sys_txt = _extract_message_text(out[0].get("content", ""))
        if "Respond ONLY with valid JSON" not in sys_txt:
            out[0]["content"] = (sys_txt + hint).strip()
    else:
        out.insert(0, {"role": "system", "content": hint.strip()})
    return out


def _strip_json_markdown_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return text


def _is_utility_short_title_request(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> bool:
    if tools or not messages or not isinstance(messages[0], dict):
        return False
    if messages[0].get("role") not in ("system", "developer"):
        return False
    sys_txt = _extract_message_text(messages[0].get("content", "")).lstrip().lower()
    return (
        sys_txt.startswith("generate a short title")
        or sys_txt.startswith("generate a concise, 3-5 word title")
        or sys_txt.startswith("create a concise title")
        or sys_txt.startswith("you name chats in a telegram assistant's chat list")
    )


def _fast_sidebar_title_from_messages(messages: list[dict[str, Any]]) -> str:
    """Derive a clean 3-4 word sidebar title in <1 ms so Goose's background title call never stalls the 27B GPU."""
    raw = _extract_message_text(messages[-1].get("content", "")) if messages and isinstance(messages[-1], dict) else ""
    body = raw
    for sep in ("---END HINTS---", "Messages:", "Conversation:", "User's first message:"):
        if sep in body:
            body = body.split(sep, 1)[-1]
    lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("<")]
    text = lines[-1] if lines else "Chat Session"
    for prefix in ("user:", "assistant:", "system:"):
        if text.lower().startswith(prefix):
            text = text[len(prefix):].strip()
    words = re.findall(r"[0-9A-Za-zА-Яа-яЁё_-]+", text)
    if not words:
        return "Chat Session"
    picked = words[:4]
    title = " ".join(picked)
    return title[0].upper() + title[1:] if title else "Chat Session"


def _make_handler(
    bridge: CuckooV2RuntimeBridge,
    default_max_tokens: int,
    include_thinking: bool,
    default_enable_thinking: bool = True,
    fast_title: bool = True,
    log_requests_path: Path | None = None,
):
    _log_lock = threading.Lock()

    def _log_req_event(rec: dict[str, Any]) -> None:
        if log_requests_path is None:
            return
        try:
            log_requests_path.parent.mkdir(parents=True, exist_ok=True)
            with _log_lock, log_requests_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            ts = dt.datetime.now().strftime("%H:%M:%S")
            print(f"[{ts}] {self.address_string()} {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                buf = bytearray()
                while True:
                    sz_line = self.rfile.readline()
                    if not sz_line:
                        break
                    chunk_sz = int(sz_line.strip().split(b";", 1)[0], 16)
                    if chunk_sz == 0:
                        self.rfile.readline()
                        break
                    if len(buf) + chunk_sz > _MAX_REQUEST_BODY_BYTES:
                        raise ValueError("Request body exceeds 32 MiB limit.")
                    buf.extend(self.rfile.read(chunk_sz))
                    self.rfile.readline()
                body = bytes(buf) if buf else b"{}"
            else:
                n = int(self.headers.get("Content-Length", "0") or "0")
                if n > _MAX_REQUEST_BODY_BYTES:
                    raise ValueError("Request body exceeds 32 MiB limit.")
                body = self.rfile.read(n) if n > 0 else b"{}"
            parsed = json.loads(body.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON root must be an object.")
            return parsed

        def _write_sse(self, payload: dict[str, Any] | str) -> None:
            chunk = (
                f"data: {payload}\n\n"
                if isinstance(payload, str)
                else f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            ).encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        def _client_disconnected(self) -> bool:
            try:
                r, _, _ = select.select([self.connection], [], [], 0.0)
                if r and self.connection.recv(1, socket.MSG_PEEK) == b"":
                    return True
            except Exception:
                return True
            return False

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            now = int(time.time())
            if path in ("/", "/health"):
                self._send_json(200, {
                    "status": "ok",
                    "model": bridge.model_id,
                    "backend": bridge.backend,
                    "mtp_enabled": bridge.mtp_enabled,
                    "kv_mode": bridge.kv_mode,
                    "max_context": bridge.max_context,
                    "diagnostics": bridge.diag,
                })
                return
            if path in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": bridge.model_id,
                        "object": "model",
                        "created": now,
                        "owned_by": "Nondual-Observer",
                        "context_length": int(bridge.max_context),
                        "max_model_len": int(bridge.max_context),
                        "max_context_length": int(bridge.max_context),
                    }],
                })
                return
            if path == "/props":
                self._send_json(200, {
                    "default_generation_settings": {
                        "n_ctx": int(bridge.max_context),
                    },
                    "total_slots": 1,
                    "model_alias": bridge.model_id,
                })
                return
            if path == "/api/tags":
                self._send_json(200, {
                    "models": [{
                        "name": f"{bridge.model_id}:latest",
                        "model": f"{bridge.model_id}:latest",
                        "modified_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "size": 15883780096,
                        "details": {
                            "format": "sph3",
                            "family": "qwen3.8",
                            "parameter_size": "27B",
                            "quantization_level": "S63_FP16_SGNE49",
                        },
                    }],
                })
                return
            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                req = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return
            if path in ("/v1/chat/completions", "/chat/completions"):
                self._handle_openai_chat(req)
                return
            if path == "/api/chat":
                self._handle_ollama_chat(req)
                return
            if path == "/api/generate":
                self._handle_ollama_generate(req)
                return
            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def _extract_params(self, req: dict[str, Any]) -> dict[str, Any]:
            opts = req.get("options") if isinstance(req.get("options"), dict) else {}
            raw_max = req.get("max_tokens")
            if raw_max is None:
                raw_max = req.get("max_completion_tokens")
            if raw_max is None:
                raw_max = opts.get("num_predict")
            max_tok = int(default_max_tokens if raw_max is None else raw_max)
            temp = max(0.0, _coalesce_num(req, opts, "temperature", 0.60))
            pp = _coalesce_num(req, opts, "presence_penalty", 0.75)
            top_p = min(1.0, max(1e-6, _coalesce_num(req, opts, "top_p", 0.95)))
            top_k = max(0, _coalesce_int(req, opts, "top_k", 20))
            seed = _coalesce_int(req, opts, "seed", 42)
            re_val = str(req.get("reasoning_effort", "")).strip().lower()
            effort = bridge.default_effort
            if re_val in ("xhigh", "medium", "low"):
                effort = re_val
            elif re_val == "high":
                effort = "xhigh"

            msgs_raw = req.get("messages") if isinstance(req.get("messages"), list) else []
            tools_raw = req.get("tools") if isinstance(req.get("tools"), list) else None
            is_util_req = _is_utility_short_title_request(msgs_raw, tools_raw)
            rf_raw = req.get("response_format")
            rf_obj = rf_raw if isinstance(rf_raw, dict) and rf_raw.get("type") in ("json_object", "json_schema") else None
            et_val = req.get("enable_thinking")
            if et_val is not None:
                enable_thinking = bool(et_val)
            else:
                if rf_obj is not None:
                    enable_thinking = False
                elif re_val in ("none", "off", "disabled", "false", "0"):
                    enable_thinking = False
                elif re_val in ("low", "medium", "high", "xhigh"):
                    enable_thinking = True
                else:
                    enable_thinking = bool(default_enable_thinking)
                if is_util_req:
                    enable_thinking = False
                    if raw_max is None:
                        max_tok = min(max_tok, 64)
            stop = _normalize_stop(req.get("stop") if req.get("stop") is not None else opts.get("stop"))
            stream_opts = req.get("stream_options") if isinstance(req.get("stream_options"), dict) else {}
            return {
                "max_tokens": max(1, max_tok),
                "temperature": temp,
                "presence_penalty": pp,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "enable_thinking": enable_thinking,
                "reasoning_effort": effort,
                "is_utility": is_util_req,
                "response_format": rf_obj,
                "stop": stop,
                "include_usage": bool(stream_opts.get("include_usage", False)),
            }

        def _handle_openai_chat(self, req: dict[str, Any]) -> None:
            messages = req.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "'messages' must be a non-empty list.", "type": "invalid_request_error"}})
                return
            tools = req.get("tools") if isinstance(req.get("tools"), list) else None
            tool_choice = req.get("tool_choice")
            tc_mode, _ = _normalize_tool_choice(tool_choice)
            parse_tools = bool(tools and tc_mode != "none")
            p = self._extract_params(req)
            fmt_messages = _apply_response_format_messages(messages, p.get("response_format"))
            prompt_fmt = bridge.format_messages(
                fmt_messages,
                enable_thinking=p["enable_thinking"],
                reasoning_effort=p["reasoning_effort"],
                tools=tools,
                tool_choice=tool_choice,
            )
            prompt_tokens = len(bridge.tok.encode(prompt_fmt, add_special_tokens=False).ids)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            model_name = str(req.get("model") or bridge.model_id)
            t_req_start = time.perf_counter()
            _log_req_event({
                "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                "event": "request",
                "cid": cid,
                "prompt_tokens": prompt_tokens,
                "n_tools": len(tools) if tools else 0,
                "n_messages": len(messages),
                "roles": [m.get("role") for m in messages if isinstance(m, dict)],
                "is_utility": bool(p.get("is_utility", False)),
                "first_sys_preview": _extract_message_text(messages[0].get("content", ""))[:120] if isinstance(messages[0], dict) else "",
                "last_user_preview": _extract_message_text(messages[-1].get("content", ""))[:120] if isinstance(messages[-1], dict) else "",
            })

            if fast_title and p.get("is_utility"):
                quick_title = _fast_sidebar_title_from_messages(messages)
                if req.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self._write_sse({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": quick_title}, "finish_reason": None}],
                    })
                    self._write_sse({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    })
                    if p["include_usage"]:
                        self._write_sse({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                            "choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 4, "total_tokens": prompt_tokens + 4},
                        })
                    self._write_sse("[DONE]")
                    return
                self._send_json(200, {
                    "id": cid, "object": "chat.completion", "created": created, "model": model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": quick_title}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 4, "total_tokens": prompt_tokens + 4},
                    "cuckoo_stats": {"fast_title": True},
                })
                return

            if req.get("stream"):
                tok_q: queue.Queue[str | None] = queue.Queue()
                cancel_ev = threading.Event()

                def _on_tok(delta: str) -> None:
                    if delta and not cancel_ev.is_set():
                        tok_q.put(delta)

                res_box, done_ev = bridge.start_generate_async(
                    prompt_fmt,
                    max_tokens=p["max_tokens"],
                    temperature=p["temperature"],
                    presence_penalty=p["presence_penalty"],
                    top_p=p["top_p"],
                    top_k=p["top_k"],
                    seed=p["seed"],
                    stop=p["stop"],
                    on_token=_on_tok,
                    cancel_event=cancel_ev,
                    is_utility=bool(p.get("is_utility", False)),
                )

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Connection", "close")
                self.end_headers()

                self._write_sse({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                })
                splitter = _LiveThinkSplitter(p["enable_thinking"], include_thinking, parse_tools=parse_tools)

                def _emit_pairs(pairs: list[tuple[str, str]]) -> None:
                    for r_txt, c_txt in pairs:
                        delta_obj: dict[str, Any] = {}
                        if c_txt:
                            delta_obj["content"] = c_txt
                        if r_txt:
                            delta_obj["reasoning_content"] = r_txt
                        if delta_obj:
                            self._write_sse({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                            })

                try:
                    while True:
                        if self._client_disconnected():
                            cancel_ev.set()
                            return
                        try:
                            piece = tok_q.get(timeout=0.05)
                            if piece:
                                _emit_pairs(splitter.feed(piece))
                        except queue.Empty:
                            if done_ev.is_set() and tok_q.empty():
                                break
                    while not tok_q.empty():
                        piece = tok_q.get_nowait()
                        if piece:
                            _emit_pairs(splitter.feed(piece))
                    _emit_pairs(splitter.flush())

                    if "err" in res_box:
                        self._write_sse({"error": {"message": str(res_box["err"]), "type": "server_error"}})
                        self._write_sse("[DONE]")
                        return

                    out = res_box["out"]
                    finish = out.get("stop_reason") or ("stop" if out.get("hit_eos", True) else "length")
                    parsed_calls: list[dict[str, Any]] = []
                    if parse_tools and splitter.tool_raw_buf:
                        rem_text, parsed_calls = parse_tool_calls(splitter.tool_raw_buf, tools=tools, tool_choice=tool_choice)
                        if parsed_calls:
                            if rem_text:
                                _emit_pairs([("", rem_text)])
                            for tc_idx, tc_item in enumerate(parsed_calls):
                                self._write_sse({
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {"tool_calls": [{
                                            "index": tc_idx,
                                            "id": tc_item["id"],
                                            "type": "function",
                                            "function": tc_item["function"],
                                        }]},
                                        "finish_reason": None,
                                    }],
                                })
                            finish = "tool_calls"
                        else:
                            _emit_pairs([("", splitter.tool_raw_buf)])

                    self._write_sse({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    })
                    if p["include_usage"]:
                        comp_toks = int(out["total_tokens"])
                        self._write_sse({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": comp_toks,
                                "total_tokens": prompt_tokens + comp_toks,
                            },
                        })
                    self._write_sse("[DONE]")
                    _log_req_event({
                        "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "event": "response_stream",
                        "cid": cid,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": int(out.get("total_tokens", 0)),
                        "prefill_s": round(float(out.get("prefill_s", 0.0)), 3),
                        "decode_tok_s": round(float(out.get("decode_tok_s", 0.0)), 2),
                        "elapsed_s": round(time.perf_counter() - t_req_start, 3),
                        "finish_reason": finish,
                        "n_tool_calls": len(parsed_calls),
                    })
                except (BrokenPipeError, ConnectionResetError, OSError):
                    cancel_ev.set()
                finally:
                    if not done_ev.is_set():
                        cancel_ev.set()
                return

            cancel_ev = threading.Event()
            res_box, done_ev = bridge.start_generate_async(
                prompt_fmt,
                max_tokens=p["max_tokens"],
                temperature=p["temperature"],
                presence_penalty=p["presence_penalty"],
                top_p=p["top_p"],
                top_k=p["top_k"],
                seed=p["seed"],
                stop=p["stop"],
                is_utility=bool(p.get("is_utility", False)),
                cancel_event=cancel_ev,
            )
            while not done_ev.wait(timeout=0.05):
                if self._client_disconnected():
                    cancel_ev.set()
                    done_ev.wait(timeout=1.0)
                    return
            if "err" in res_box:
                self._send_json(500, {"error": {"message": str(res_box["err"]), "type": "server_error"}})
                return
            out = res_box["out"]

            reasoning, answer = _split_think(out["text"])
            parsed_calls = []
            if parse_tools:
                answer, parsed_calls = parse_tool_calls(answer, tools=tools, tool_choice=tool_choice)
            elif p.get("response_format") is not None:
                answer = _strip_json_markdown_fence(answer)
            if parsed_calls:
                visible: str | None = (
                    f"<think>\n{reasoning}\n</think>\n\n{answer}".strip()
                    if (include_thinking and reasoning)
                    else (answer or None)
                )
                finish = "tool_calls"
            else:
                visible = f"<think>\n{reasoning}\n</think>\n\n{answer}" if (include_thinking and reasoning) else answer
                finish = out.get("stop_reason") or ("stop" if out.get("hit_eos", True) else "length")

            msg_obj: dict[str, Any] = {"role": "assistant", "content": visible, "reasoning_content": reasoning}
            if parsed_calls:
                msg_obj["tool_calls"] = parsed_calls
            comp_toks = int(out["total_tokens"])
            _log_req_event({
                "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                "event": "response_sync",
                "cid": cid,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": comp_toks,
                "decode_tok_s": round(float(out.get("decode_tok_s", 0.0)), 2),
                "finish_reason": finish,
            })
            self._send_json(200, {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_tokens + comp_toks,
                },
                "cuckoo_stats": {
                    "decode_tok_s": round(float(out.get("decode_tok_s", 0.0)), 2),
                    "prefill_s": round(float(out.get("prefill_s", 0.0)), 3),
                    "prefix_cache_hit": bool(out.get("prefix_cache_hit", False)),
                    "prefix_cached_tokens": int(out.get("prefix_cached_tokens", 0)),
                    "closed_think": bool(out.get("closed_think", False)),
                    "mtp_enabled": bool(out.get("mtp_enabled", bridge.mtp_enabled)),
                    "kv_mode": out.get("kv_mode", bridge.kv_mode),
                },
            })

        def _handle_ollama_chat(self, req: dict[str, Any]) -> None:
            messages = req.get("messages") or []
            p = self._extract_params(req)
            prompt_fmt = bridge.format_messages(
                messages, enable_thinking=p["enable_thinking"], reasoning_effort=p["reasoning_effort"]
            )
            try:
                out = bridge.generate(
                    prompt_fmt,
                    max_tokens=p["max_tokens"],
                    temperature=p["temperature"],
                    presence_penalty=p["presence_penalty"],
                    top_p=p["top_p"],
                    top_k=p["top_k"],
                    seed=p["seed"],
                    stop=p["stop"],
                    is_utility=bool(p.get("is_utility", False)),
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
                return
            reasoning, answer = _split_think(out["text"])
            visible = f"<think>\n{reasoning}\n</think>\n\n{answer}" if (include_thinking and reasoning) else answer
            payload = {
                "model": req.get("model") or bridge.model_id,
                "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "message": {"role": "assistant", "content": visible, "thinking": reasoning},
                "done": True,
                "eval_count": int(out["total_tokens"]),
                "eval_duration": int(float(out.get("decode_s", 0.0)) * 1e9),
            }
            if req.get("stream", True):
                raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(200, payload)

        def _handle_ollama_generate(self, req: dict[str, Any]) -> None:
            prompt = str(req.get("prompt", ""))
            p = self._extract_params(req)
            prompt_fmt = bridge.format_prompt(
                prompt, enable_thinking=p["enable_thinking"], reasoning_effort=p["reasoning_effort"]
            )
            try:
                out = bridge.generate(
                    prompt_fmt,
                    max_tokens=p["max_tokens"],
                    temperature=p["temperature"],
                    presence_penalty=p["presence_penalty"],
                    top_p=p["top_p"],
                    top_k=p["top_k"],
                    seed=p["seed"],
                    stop=p["stop"],
                    is_utility=bool(p.get("is_utility", False)),
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
                return
            reasoning, answer = _split_think(out["text"])
            visible = f"<think>\n{reasoning}\n</think>\n\n{answer}" if (include_thinking and reasoning) else answer
            payload = {
                "model": req.get("model") or bridge.model_id,
                "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "response": visible,
                "thinking": reasoning,
                "done": True,
                "eval_count": int(out["total_tokens"]),
                "eval_duration": int(float(out.get("decode_s", 0.0)) * 1e9),
            }
            if req.get("stream", True):
                raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(200, payload)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Cuckoo v2 (Qwen3.8-27B) Local OpenAI & Ollama API Server")
    ap.add_argument("--sph", type=Path, required=True, help="Path to Cuckoo v2 27B .sph file")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to Qwen3.8 tokenizer.json")
    ap.add_argument("--mtp-sph", type=Path, default=None, help="Path to MTP_Qwen38_27B_v35_S255_FP16.sph")
    ap.add_argument("--backend", choices=["auto", "julia", "mlx"], default="auto")
    ap.add_argument("--draft-steps", type=int, choices=[1, 2, 3], default=2)
    ap.add_argument("--init-seq", type=int, default=16384, help="Initial KV capacity for Julia worker (auto-expands to 256K)")
    ap.add_argument("--max-context", type=int, default=65536)
    ap.add_argument("--kv-mode", choices=["k4v4_s63", "k8v4_s63", "dense"], default="k4v4_s63")
    ap.add_argument("--effort", choices=["xhigh", "medium", "low"], default="medium")
    ap.add_argument("--no-cat0", action="store_true")
    ap.add_argument("--julia-bin", type=str, default="julia")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model-id", type=str, default="cuckoo-v2-27b")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--include-thinking", action="store_true")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--no-fast-title", action="store_true", help="Run Goose sidebar title calls on the 27B GPU instead of instant <1ms extraction")
    ap.add_argument("--log-requests", type=Path, default=None)
    args = ap.parse_args()

    for label, p_arg in [("--sph", args.sph), ("--tokenizer", args.tokenizer)]:
        if not p_arg.is_file():
            ap.error(f"{label} file not found: {p_arg}")
    if args.mtp_sph is not None and not args.mtp_sph.is_file():
        ap.error(f"--mtp-sph file not found: {args.mtp_sph}")

    bridge = CuckooV2RuntimeBridge(
        sph_path=args.sph,
        tokenizer_path=args.tokenizer,
        backend=args.backend,
        mtp_sph_path=args.mtp_sph,
        draft_steps=args.draft_steps,
        init_seq=args.init_seq,
        max_context=args.max_context,
        model_id=args.model_id,
        kv_mode=args.kv_mode,
        default_effort=args.effort,
        cat0_sparse=(not args.no_cat0),
        julia_bin=args.julia_bin,
    )
    server = _ReusableThreadingHTTPServer(
        (args.host, args.port),
        _make_handler(
            bridge,
            args.max_tokens,
            args.include_thinking,
            default_enable_thinking=(not args.no_thinking),
            fast_title=(not args.no_fast_title),
            log_requests_path=args.log_requests,
        ),
    )
    print(
        f"[CUCKOO-V2-SERVER] Listening on http://{args.host}:{args.port} | "
        f"model={args.model_id} | backend={bridge.backend} | kv={bridge.kv_mode} | "
        f"max_ctx={bridge.max_context} | mtp={bridge.mtp_enabled}\n"
        f"  OpenAI Base URL: http://{args.host}:{args.port}/v1\n"
        f"  OpenAI Chat API: http://{args.host}:{args.port}/v1/chat/completions",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[CUCKOO-V2-SERVER] Shutting down.", flush=True)
    finally:
        server.server_close()
        bridge.shutdown()


if __name__ == "__main__":
    main()
