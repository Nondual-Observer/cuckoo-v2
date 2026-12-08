#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_repo_integrity.py
Offline integrity, SHA-256, security/purity, markdown-link, dash-purity, and
Python syntax verifier for Nondual-Observer/cuckoo-v2.
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import re
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "verification" / "SHA256_MANIFEST.json"
CERT = REPO / "verification" / "METRICS_CERTIFICATE.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cert = json.loads(CERT.read_text(encoding="utf-8"))

    # 1. Verify all SHA-256 entries and ensure zero junk or >100MB files
    checked = 0
    for rel, expected in sorted(man["files_sha256"].items()):
        p = REPO / rel
        assert p.exists(), f"Missing file in manifest: {rel}"
        got = sha256_file(p)
        assert got == expected, f"SHA-256 mismatch for {rel}: expected {expected}, got {got}"
        checked += 1

    skip_roots = {".git", "weights", ".venv", "venv"}

    for p in sorted(REPO.rglob("*")):
        rel_parts = p.relative_to(REPO).parts
        if rel_parts and rel_parts[0] in skip_roots:
            continue
        if p.is_dir():
            assert p.name != "__pycache__", f"Found __pycache__: {p.relative_to(REPO)}"
            continue
        assert not p.name.startswith("._"), f"Found AppleDouble junk file: {p.relative_to(REPO)}"
        assert p.name != ".DS_Store", f"Found .DS_Store: {p.relative_to(REPO)}"
        assert p.stat().st_size < 100 * 1024 * 1024, f"File exceeds 100 MB: {p.relative_to(REPO)}"

    # 2. Verify zero em/en-dashes and zero local host path leaks
    host_prefix = "/" + "Users/"
    vol_prefix = "/" + "Volumes/"
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

    text_checked = 0
    md_checked = 0
    for p in sorted(REPO.rglob("*")):
        rel_parts = p.relative_to(REPO).parts
        if rel_parts and rel_parts[0] in skip_roots:
            continue
        if p.is_dir() or p.suffix in (".png", ".jpg", ".npy", ".bin", ".sph"):
            continue
        txt = p.read_text(encoding="utf-8")
        rel = str(p.relative_to(REPO))
        text_checked += 1
        assert "\u2014" not in txt and "\u2013" not in txt, f"Em/en-dash found in {rel}"
        if p.name != "verify_repo_integrity.py":
            assert host_prefix not in txt, f"Host path leak in {rel}"
            assert vol_prefix not in txt, f"Volume path leak in {rel}"
            assert "@gmail.com" not in txt and "@yandex." not in txt, f"Email leak in {rel}"
        if p.suffix == ".md":
            md_checked += 1
            for m in link_re.finditer(txt):
                target = m.group(1).strip()
                if target.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                target_path = target.split("#", 1)[0]
                if not target_path:
                    continue
                resolved = (p.parent / target_path).resolve()
                assert resolved.exists(), f"Broken relative link in {rel}: {target}"

    # 3. Verify LICENSE patent reservation string
    lic_txt = (REPO / "LICENSE").read_text(encoding="utf-8")
    assert "No patent license is granted for commercial use." in lic_txt, "Missing patent reservation in LICENSE"

    # 4. Syntax-check all Python files in an isolated temp dir (zero __pycache__)
    py_files = [p for p in sorted(REPO.rglob("*.py")) if p.relative_to(REPO).parts[0] not in skip_roots]
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, pyf in enumerate(py_files):
            py_compile.compile(str(pyf), cfile=str(Path(tmpdir) / f"check_{i}.pyc"), doraise=True)

    # 5. Cross-check certificate key benchmark totals against bundled JSON reports
    bdir = REPO / "benchmarks"
    lcb = json.loads((bdir / "v35_livecodebench_v6_175_FINAL_report.json").read_text(encoding="utf-8"))
    gpqa = json.loads((bdir / "v35_81k_gpqa_diamond_198_FINAL_report.json").read_text(encoding="utf-8"))
    ifb = json.loads((bdir / "v35_81k_ifbench_300_FINAL_report.json").read_text(encoding="utf-8"))
    aal = json.loads((bdir / "v35_aalcr_100_128k_report.json").read_text(encoding="utf-8"))
    fh = cert["full_horizon_benchmarks_773_tasks"]
    assert (lcb["n"], lcb["passed"]) == (fh["LiveCodeBench_v6_81k"]["n"], fh["LiveCodeBench_v6_81k"]["passed"])
    assert (gpqa["n"], gpqa["passed"]) == (fh["GPQA_Diamond_81k"]["n"], fh["GPQA_Diamond_81k"]["passed"])
    assert (ifb["n"], ifb["prompt_strict_ok"]) == (fh["IFBench_81k"]["n"], fh["IFBench_81k"]["prompt_strict_ok"])
    assert (aal["n_total"], aal["correct"]) == (fh["AA_LCR_v1_1_128k"]["n"], fh["AA_LCR_v1_1_128k"]["passed"])

    print(
        f"[PASS] Verified {checked} SHA-256 checksums, {text_checked} text files "
        f"({md_checked} markdown docs, 0 broken links, 0 em/en dashes, 0 path leaks, 0 junk), "
        f"{len(py_files)} Python scripts (0 __pycache__), LICENSE patent lock, and 773-task certificate!"
    )


if __name__ == "__main__":
    main()
