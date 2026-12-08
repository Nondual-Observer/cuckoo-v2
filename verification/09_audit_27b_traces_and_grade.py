#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_audit_27b_traces_and_grade.py
================================================================================
Strict Track Auditor + Multi-Domain Grader for Qwen3.8-27B:
  - Separates every truncated/long trace into:
      1) CLASS_A_PRE_THINK_LOOP: repeated n-gram loop BEFORE </think> (Door stall)
      2) CLASS_B_POST_THINK_LOOP: repeated n-gram loop AFTER </think> (Answer/List stall)
      3) PRODUCTIVE_LIMIT: hit token cap without looping
      4) CLEAN_DONE: closed </think> (if thinking) and hit EOS cleanly
  - Grades exact answers for Math (\boxed{}), GPQA-Diamond (A/B/C/D), AIME26, HMMT26,
    DeepMath-BF16-Paired (with BF16 paired diff!), and Code syntax check.
================================================================================
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

IFB_REPO = Path(
    "./local_path"
    "_DOTNet_Research/71_QWEN35_9B_FLAGSHIP_SGNE_CC_AND_SPH15/all_spheres_v1_a100/datasets_v2/ifbench/IFBench_repo"
)
IFB_VENV_PY = IFB_REPO.parent / ".venv_ifbench/bin/python"
_IFB_LIB: Any = False  # False=uninit, None=unavailable in-proc
_IFB_REFS: dict[str, dict[str, Any]] | None = None


def _get_ifb():
    global _IFB_LIB, _IFB_REFS
    if _IFB_REFS is None and IFB_REPO.exists():
        raw_p = IFB_REPO / "data/IFBench_test.jsonl"
        _IFB_REFS = {}
        for ln in raw_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                _IFB_REFS[str(r["key"])] = r
    if _IFB_LIB is False and IFB_REPO.exists():
        try:
            if str(IFB_REPO) not in sys.path:
                sys.path.insert(0, str(IFB_REPO))
            import evaluation_lib  # type: ignore
            _IFB_LIB = evaluation_lib
        except Exception:
            _IFB_LIB = None
    return _IFB_LIB, _IFB_REFS


def _grade_ifb_strict(key: str, ans_part: str) -> bool | None:
    elib, refs = _get_ifb()
    if refs is None or key not in refs:
        return None
    ref = refs[key]
    if elib is not None:
        inp = elib.InputExample(
            key=ref["key"],
            instruction_id_list=ref["instruction_id_list"],
            prompt=ref["prompt"],
            kwargs=ref["kwargs"],
        )
        out_s = elib.test_instruction_following_strict(inp, {ref["prompt"]: ans_part})
        return bool(out_s.follow_all_instructions)
    if IFB_VENV_PY.exists():
        payload = json.dumps({"ref": ref, "ans": ans_part, "repo": str(IFB_REPO)})
        code = (
            "import json, sys; d=json.loads(sys.stdin.read()); sys.path.insert(0, d['repo']); "
            "import evaluation_lib as el; r=d['ref']; "
            "inp=el.InputExample(key=r['key'], instruction_id_list=r['instruction_id_list'], prompt=r['prompt'], kwargs=r['kwargs']); "
            "print('1' if el.test_instruction_following_strict(inp, {r['prompt']: d['ans']}).follow_all_instructions else '0')"
        )
        r = subprocess.run([str(IFB_VENV_PY), "-c", code], input=payload, text=True, capture_output=True, timeout=20)
        if r.returncode == 0:
            return r.stdout.strip().endswith("1")
    return None


def _extract_code_block(text: str) -> str:
    blocks = re.findall(r"```[a-zA-Z0-9_+#-]*\n(.*?)```", text, flags=re.S)
    return blocks[-1].strip() if blocks else text.strip()


def _grade_code_mple(ans_part: str, gr: dict[str, Any]) -> bool:
    lang = str(gr.get("language", "")).lower()
    prefix = str(gr.get("prompt_prefix", ""))
    tests = str(gr.get("tests", ""))
    code = _extract_code_block(ans_part)
    if not code:
        return False
    # If model repeated prefix/signature, don't duplicate it
    src = code if (not prefix.strip() or prefix.strip().splitlines()[-1].strip() in code) else (prefix + "\n" + code)
    full_src = src + "\n\n" + tests + "\n"
    try:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            if lang == "python":
                fp = tdp / "sol.py"; fp.write_text(full_src, encoding="utf-8")
                r = subprocess.run(["python3", str(fp)], capture_output=True, timeout=6)
                return r.returncode == 0
            if lang in ("js", "javascript"):
                fp = tdp / "sol.js"; fp.write_text(full_src, encoding="utf-8")
                r = subprocess.run(["node", str(fp)], capture_output=True, timeout=6)
                return r.returncode == 0
            if lang in ("cpp", "c++"):
                fp = tdp / "sol.cpp"; fp.write_text(full_src, encoding="utf-8")
                exe = tdp / "sol"
                c = subprocess.run(["clang++", "-std=c++17", "-O1", str(fp), "-o", str(exe)], capture_output=True, timeout=15)
                if c.returncode != 0:
                    return False
                r = subprocess.run([str(exe)], capture_output=True, timeout=6)
                return r.returncode == 0
    except Exception:
        return False
    return False


def detect_repetition_loop(text: str) -> tuple[bool, int, str]:
    """Detect real character/line/phrase repetition loops in the tail of output_text."""
    if not text or len(text) < 200:
        return False, 0, ""
    clean = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").rstrip()
    if len(clean) < 200:
        return False, 0, ""
    tail = clean[-4000:]
    # 1. Exact substring repeat (window 24..160 chars repeating >= 4 times in tail)
    for w in (120, 80, 48, 28):
        if len(tail) < w * 4:
            continue
        probe = tail[-w:]
        if probe.strip() and tail.count(probe) >= 4:
            return True, tail.count(probe), probe[:80].replace("\n", "\\n")
    # 2. Repeated lines in last 40 non-empty lines
    lines = [ln.strip() for ln in tail.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 8:
        counts: dict[str, int] = {}
        for ln in lines[-40:]:
            counts[ln] = counts.get(ln, 0) + 1
        top_ln, top_c = max(counts.items(), key=lambda kv: kv[1])
        if top_c >= 5:
            return True, top_c, top_ln[:80]
    return False, 0, ""


def extract_boxed(text: str) -> str:
    """Extract last \\boxed{...} handling nested braces cleanly."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def norm_ans(s: str) -> str:
    s = str(s or "").strip()
    s = s.replace("$", "").replace(",", "").replace(" ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\^\{\\circ\}|\^\\circ|\\circ|°", "", s)
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    s = re.sub(r"^\\mathrm\{(.*)\}$", r"\1", s)
    s = re.sub(r"^[a-zA-Z](?:\([a-zA-Z0-9,]+\))?=", "", s)
    return s.lower()


def _latex_to_sympy_expr(raw: str):
    import sympy as sp
    s = str(raw or "").strip().replace("$", "").replace(",", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\^\{\\circ\}|\^\\circ|\\circ|°", "", s)
    s = re.sub(r"^\\(?:text|mathrm)\{(.*)\}$", r"\1", s)
    s = re.sub(r"^[a-zA-Z](?:\([a-zA-Z0-9,]+\))?\s*=\s*", "", s)
    s = s.replace("\\pi", "(pi)").replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")

    # Recursively expand \frac{A}{B}, \sqrt[n]{A}, \sqrt{A}, and ^{...}
    def _find_brace(txt: str, pos: int) -> tuple[str, int] | None:
        if pos >= len(txt) or txt[pos] != "{":
            return None
        d = 1
        j = pos + 1
        while j < len(txt) and d > 0:
            if txt[j] == "{":
                d += 1
            elif txt[j] == "}":
                d -= 1
            j += 1
        return (txt[pos + 1:j - 1], j) if d == 0 else None

    for _ in range(24):
        changed = False
        m_fr = s.find("\\frac")
        if m_fr >= 0:
            b1 = _find_brace(s, m_fr + 5)
            if b1 is not None:
                b2 = _find_brace(s, b1[1])
                if b2 is not None:
                    s = s[:m_fr] + f"(({b1[0]})/({b2[0]}))" + s[b2[1]:]
                    changed = True
        m_sqn = re.search(r"\\sqrt\[([^\[\]]+)\]", s)
        if m_sqn:
            b1 = _find_brace(s, m_sqn.end())
            if b1 is not None:
                s = s[:m_sqn.start()] + f"(({b1[0]})**(1/({m_sqn.group(1)})))" + s[b1[1]:]
                changed = True
        m_sq = s.find("\\sqrt")
        if m_sq >= 0 and (m_sq + 5 >= len(s) or s[m_sq + 5] != "["):
            b1 = _find_brace(s, m_sq + 5)
            if b1 is not None:
                s = s[:m_sq] + f"sqrt({b1[0]})" + s[b1[1]:]
                changed = True
            elif m_sq + 5 < len(s) and s[m_sq + 5].isdigit():
                m_d = re.match(r"\d+", s[m_sq + 5:])
                assert m_d is not None
                dg = m_d.group(0)
                s = s[:m_sq] + f"sqrt({dg})" + s[m_sq + 5 + len(dg):]
                changed = True
        m_pw = s.find("^")
        if m_pw >= 0:
            b1 = _find_brace(s, m_pw + 1)
            if b1 is not None:
                s = s[:m_pw] + f"**({b1[0]})" + s[b1[1]:]
                changed = True
            else:
                s = s[:m_pw] + "**" + s[m_pw + 1:]
                changed = True
        if not changed:
            break

    s = s.replace("{", "(").replace("}", ")").replace(" ", "")
    # Implicit multiplication: 5sqrt(5), 50(1-...), )(...), )sqrt(...)
    s = re.sub(r"(\d)(\()", r"\1*\2", s)
    s = re.sub(r"(\d)(sqrt|pi)", r"\1*\2", s)
    s = re.sub(r"(\))(\(|sqrt|pi|\d)", r"\1*\2", s)
    return sp.sympify(s, locals={"pi": sp.pi, "sqrt": sp.sqrt})


def math_answers_equiv(pred_raw: str, gold_raw: str) -> bool:
    if norm_ans(pred_raw) == norm_ans(gold_raw):
        return True
    try:
        import sympy as sp
        ep = _latex_to_sympy_expr(pred_raw)
        eg = _latex_to_sympy_expr(gold_raw)
        if ep.free_symbols != eg.free_symbols:
            return False
        # Avoid blow-up on giant exponents like 3**2025 or 2**101: check high-precision float / log first, then simplify
        if not ep.free_symbols:
            vp = complex(ep.evalf(60))
            vg = complex(eg.evalf(60))
            scale = max(abs(vg), abs(vp), 1.0)
            if abs(vp - vg) <= 1e-35 * scale:
                return True
            if abs(vp - vg) > 1e-9 * scale:
                return False
        return bool(sp.simplify(ep - eg) == 0)
    except Exception:
        return False


def grade_row(rec: dict[str, Any]) -> bool | None:
    dom = str(rec.get("domain", "")).lower()
    txt = str(rec.get("output_text", ""))
    closed = bool(rec.get("closed_think", "</think>" in txt))
    ans_part = txt.split("</think>", 1)[-1].replace("<|im_end|>", "").replace("<|endoftext|>", "").strip() if "</think>" in txt else ""

    gr = rec.get("grader")
    if isinstance(gr, dict) and gr.get("type") == "ifbench_official":
        if not closed:
            return False
        k = str(gr.get("key") or str(rec.get("task_id", "")).replace("IFB_", ""))
        return _grade_ifb_strict(k, ans_part)
    if isinstance(gr, dict) and gr.get("type") == "code_compiler_mple":
        if not closed:
            return False
        return _grade_code_mple(ans_part, gr)

    gold = str(rec.get("answer", "")).strip()
    if not gold:
        return None
    if not closed:
        return False
    if dom.startswith("gpqa"):
        bx = extract_boxed(ans_part) or extract_boxed(txt)
        m = re.search(r"\b([A-D])\b", bx.upper()) if bx else None
        if not m:
            m2 = re.findall(r"(?:answer|option)\s*(?:is|:)?\s*\(?([A-D])\)?", ans_part[-400:], re.I)
            pred = m2[-1].upper() if m2 else ""
        else:
            pred = m.group(1)
        return pred == gold.upper()
    if any(k in dom for k in ("math", "hmmt", "aime")):
        bx = extract_boxed(ans_part) or extract_boxed(txt)
        if not bx:
            return False
        return math_answers_equiv(bx, gold)
    return None


def audit_jsonl(path: Path) -> dict[str, Any]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cats = {"CLEAN_DONE": 0, "CLASS_A_PRE_THINK_LOOP": 0, "CLASS_B_POST_THINK_LOOP": 0, "PRODUCTIVE_LIMIT": 0}
    loops = []
    graded_by_dom: dict[str, list[bool]] = {}
    tot_tok = 0
    tot_think = 0
    for r in rows:
        txt = str(r.get("output_text", ""))
        gt = int(r.get("gen_tokens", 0))
        tot_tok += gt
        tot_think += int(r.get("think_tokens", 0))
        hit_eos = bool(r.get("hit_eos", False))
        closed = bool(r.get("closed_think", "</think>" in txt))
        is_lp, rep_n, pat = detect_repetition_loop(txt)
        if is_lp:
            cls = "CLASS_B_POST_THINK_LOOP" if closed else "CLASS_A_PRE_THINK_LOOP"
            cats[cls] += 1
            loops.append({"task_id": r["task_id"], "domain": r.get("domain"), "class": cls, "gen_tokens": gt, "rep_n": rep_n, "pat": pat})
        elif not hit_eos:
            cats["PRODUCTIVE_LIMIT"] += 1
        else:
            cats["CLEAN_DONE"] += 1

        ok = grade_row(r)
        if ok is not None:
            dom = str(r.get("domain", "other"))
            graded_by_dom.setdefault(dom, []).append(ok)

    dom_acc = {d: f"{sum(v)}/{len(v)} ({100*sum(v)/len(v):.1f}%)" for d, v in sorted(graded_by_dom.items())}
    all_g = [x for v in graded_by_dom.values() for x in v]
    return {
        "file": path.name,
        "n": len(rows),
        "categories": cats,
        "n_loops_total": len(loops),
        "n_class_a_pre_think": cats["CLASS_A_PRE_THINK_LOOP"],
        "n_class_b_post_think": cats["CLASS_B_POST_THINK_LOOP"],
        "avg_gen_tokens": round(tot_tok / max(len(rows), 1), 1),
        "avg_think_tokens": round(tot_think / max(len(rows), 1), 1),
        "graded_overall": f"{sum(all_g)}/{len(all_g)} ({100*sum(all_g)/max(len(all_g),1):.1f}%)" if all_g else "N/A",
        "graded_by_domain": dom_acc,
        "loops": loops,
    }


def paired_diff(base_path: Path, patch_path: Path) -> dict[str, Any]:
    """Per-task paired diff: rescued, regressed_to_loop, regressed_acc, premature_close."""
    b_rows = {str(r["task_id"]): r for r in (json.loads(l) for l in base_path.read_text(encoding="utf-8").splitlines() if l.strip())}
    p_rows = {str(r["task_id"]): r for r in (json.loads(l) for l in patch_path.read_text(encoding="utf-8").splitlines() if l.strip())}
    common = [k for k in b_rows if k in p_rows]
    rescued_loop, regressed_loop, gained_acc, regressed_acc, premature_close = [], [], [], [], []
    d_toks = []
    for tid in common:
        rb, rp = b_rows[tid], p_rows[tid]
        lb = detect_repetition_loop(str(rb.get("output_text", "")))[0]
        lp = detect_repetition_loop(str(rp.get("output_text", "")))[0]
        if lb and not lp:
            rescued_loop.append(tid)
        elif (not lb) and lp:
            regressed_loop.append(tid)
        gb, gp = grade_row(rb), grade_row(rp)
        if gb is not None and gp is not None:
            if (not gb) and gp:
                gained_acc.append(tid)
            elif gb and (not gp):
                regressed_acc.append(tid)
        tb, tp = int(rb.get("think_tokens", 0)), int(rp.get("think_tokens", 0))
        if tb > 200 and tp < max(32, int(0.15 * tb)) and (gp is False):
            premature_close.append({"task_id": tid, "base_think": tb, "patch_think": tp})
        d_toks.append(int(rp.get("gen_tokens", 0)) - int(rb.get("gen_tokens", 0)))
    return {
        "base": base_path.name,
        "patch": patch_path.name,
        "n_paired": len(common),
        "rescued_from_loop": rescued_loop,
        "regressed_to_loop": regressed_loop,
        "gained_acc": gained_acc,
        "regressed_acc": regressed_acc,
        "premature_close": premature_close,
        "mean_delta_gen_tokens": round(sum(d_toks) / max(len(d_toks), 1), 1),
        "GATE_METH369_ZERO_NEW_LOOPS": (len(regressed_loop) == 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--diff", nargs=2, type=Path, metavar=("BASE", "PATCH"), default=None)
    args = ap.parse_args()
    for p in args.files:
        rep = audit_jsonl(p)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    if args.diff is not None:
        print(json.dumps(paired_diff(args.diff[0], args.diff[1]), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
