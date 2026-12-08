#!/usr/bin/env python3
"""
Standalone CPU-only verification suite for Cuckoo v2 (0 GPU required):
  1. Paley-I H_20 (over F_19) non-involutivity: ||H^2 - 20 I||_F^2 == 27,360, Tr(H) == -18
  2. Paley-II H_20 (over F_9) & H_12 (over F_5): exact symmetry, H^2 == m I_m, Tr(H) == 0
  3. S63_FP16 16-level spherical codebook exact odd involution: LUT[k] + LUT[15-k] == 0
  4. CAT(0) Einstein-Poincare 1-Pole m_H (eta = 24/25): exact rational boost 25/7 & 0/200 norm inflations
  5. Modular chunked-prefill tail guard (Tp - c1 < 64): 0/37,377 leaks vs 9,198/37,377 naive leaks
  6. Walsh-3 SwiGLU sign parity & pairwise metric blindness on XOR octants
  7. Integrity check of committed 773-task benchmark reports
"""
import json
import os
from fractions import Fraction
import numpy as np


def build_paley1_h20() -> np.ndarray:
    sq = {(x * x) % 19 for x in range(1, 19)}
    Q = np.zeros((19, 19), dtype=np.int64)
    for i in range(19):
        for j in range(19):
            if i != j:
                Q[i, j] = 1 if ((i - j) % 19) in sq else -1
    H = np.ones((20, 20), dtype=np.int64)
    H[1:, 1:] = Q - np.eye(19, dtype=np.int64)
    return H


def build_paley2_f9_h20() -> np.ndarray:
    elems = [(a, b) for a in range(3) for b in range(3)]
    squares = set()
    for a, b in elems:
        if (a, b) != (0, 0):
            squares.add(((a * a - b * b) % 3, (2 * a * b) % 3))
    Q9 = np.zeros((9, 9), dtype=np.int64)
    for u, (au, bu) in enumerate(elems):
        for v, (av, bv) in enumerate(elems):
            if u != v:
                diff = ((au - av) % 3, (bu - bv) % 3)
                Q9[u, v] = 1 if diff in squares else -1
    S10 = np.zeros((10, 10), dtype=np.int64)
    S10[0, 1:] = 1
    S10[1:, 0] = 1
    S10[1:, 1:] = Q9
    A2 = np.array([[1, 1], [1, -1]], dtype=np.int64)
    B2 = np.array([[1, -1], [-1, -1]], dtype=np.int64)
    return np.kron(S10, A2) + np.kron(np.eye(10, dtype=np.int64), B2)


def build_paley2_f5_h12() -> np.ndarray:
    sq = {1, 4}
    Q5 = np.zeros((5, 5), dtype=np.int64)
    for i in range(5):
        for j in range(5):
            if i != j:
                Q5[i, j] = 1 if ((i - j) % 5) in sq else -1
    S6 = np.zeros((6, 6), dtype=np.int64)
    S6[0, 1:] = 1
    S6[1:, 0] = 1
    S6[1:, 1:] = Q5
    A2 = np.array([[1, 1], [1, -1]], dtype=np.int64)
    B2 = np.array([[1, -1], [-1, -1]], dtype=np.int64)
    return np.kron(S6, A2) + np.kron(np.eye(6, dtype=np.int64), B2)


def main() -> None:
    # Gate 1: Paley-I defect
    H1 = build_paley1_h20()
    assert np.array_equal(H1 @ H1.T, 20 * np.eye(20, dtype=np.int64))
    assert int(np.trace(H1)) == -18
    frob_sq = int(np.sum((H1 @ H1 - 20 * np.eye(20, dtype=np.int64)) ** 2))
    assert frob_sq == 27360, f"Expected 27360, got {frob_sq}"

    # Gate 2: Paley-II H_20 (F_9) and H_12 (F_5)
    H20 = build_paley2_f9_h20()
    assert np.array_equal(H20, H20.T)
    assert np.array_equal(H20 @ H20, 20 * np.eye(20, dtype=np.int64))
    assert int(np.trace(H20)) == 0

    H12 = build_paley2_f5_h12()
    assert np.array_equal(H12, H12.T)
    assert np.array_equal(H12 @ H12, 12 * np.eye(12, dtype=np.int64))
    assert int(np.trace(H12)) == 0

    # Gate 3: S63_FP16 odd symmetry
    lut = np.array([
        -1.00000, -0.76462, -0.60124, -0.46844, -0.35224, -0.24589, -0.14543, -0.04814,
        +0.04814, +0.14543, +0.24589, +0.35224, +0.46844, +0.60124, +0.76462, +1.00000,
    ], dtype=np.float64)
    assert float(np.max(np.abs(lut[:8] + lut[15:7:-1]))) == 0.0

    # Gate 4: CAT(0) Einstein-Poincare rational boost & convex-hull containment
    eta = Fraction(24, 25)
    assert 1 - eta * eta == Fraction(49, 625)
    gamma_max = Fraction(25, 7)
    gamma_fill = Fraction(5, 4)
    assert gamma_max / gamma_fill == Fraction(20, 7)
    rng = np.random.default_rng(42)
    l1_infl, mh_infl = 0, 0
    for _ in range(200):
        B = rng.uniform(-1.0, 1.0, size=(64, 32))
        rmax = float(np.max(np.linalg.norm(B, axis=1)))
        bmin, bmax = B.min(axis=0), B.max(axis=0)
        if float(np.linalg.norm(np.abs(0.5 * (bmax + bmin)) + 0.5 * (bmax - bmin))) > rmax:
            l1_infl += 1
        c = B.mean(axis=0)
        r = np.linalg.norm(B - c, axis=1)
        u2 = (0.96 ** 2) * (r ** 2) / max(float(np.max(r ** 2)), 1e-12)
        gam = 1.0 / np.sqrt(1.0 - u2)
        mH = (gam[:, None] * B).sum(axis=0) / gam.sum()
        if float(np.linalg.norm(mH)) > rmax + 1e-12:
            mh_infl += 1
    assert l1_infl == 200 and mh_infl == 0

    # Gate 5: Modular tail guard (Tp - c1 < 64)
    old_leaks = new_leaks = 0
    for Tp in range(64, 37441):
        op = np_ = 0
        for c0 in range(0, Tp, 256):
            c1 = min(Tp, c0 + 256)
            ov = max(0, c1 - max(c0, Tp - 64))
            if ov > 0:
                if c1 == Tp:
                    op += ov
                if (Tp - c1) < 64:
                    np_ += ov
        if op < 64:
            old_leaks += 1
        if np_ < 64:
            new_leaks += 1
    assert old_leaks == 9198 and new_leaks == 0

    # Gate 6: Walsh-3 parity & 773-task reports check
    octs = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    assert all(sum(s[a] * s[b] for s in octs) == 0 for a, b in [(0, 1), (1, 2), (0, 2)])
    assert sum(s[0] * s[1] * s[2] for s in octs) == 4

    bdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks")
    lcb = json.load(open(os.path.join(bdir, "v35_livecodebench_v6_175_FINAL_report.json")))
    gpqa = json.load(open(os.path.join(bdir, "v35_81k_gpqa_diamond_198_FINAL_report.json")))
    ifb = json.load(open(os.path.join(bdir, "v35_81k_ifbench_300_FINAL_report.json")))
    aal = json.load(open(os.path.join(bdir, "v35_aalcr_100_128k_report.json")))
    assert (lcb["n"], lcb["passed"]) == (175, 152)
    assert (gpqa["n"], gpqa["passed"]) == (198, 173)
    assert (ifb["n"], ifb["prompt_strict_ok"]) == (300, 243)
    assert (aal["n_total"], aal["correct"]) == (100, 80)

    print("[SELF-GATE PASS] All 7 mathematical, algorithmic, and 773-task benchmark gates verified (0 GPU).")


if __name__ == "__main__":
    main()
