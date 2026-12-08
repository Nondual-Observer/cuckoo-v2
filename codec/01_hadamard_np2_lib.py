#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_hadamard_np2_lib.py
================================================================================
Exact Non-Power-of-2 Hadamard Matrix Construction Library (Paley I, Paley II,
Sylvester, Kronecker Product, 1-Round & 2-Round Randomized Hadamard Transforms)
for Qwen3.5 / Qwen3.8 / Llama Spherical Quantization (`SPH v4.0`).

Covers EVERY exact non-power-of-2 dimension of Qwen3.5-4B, Qwen3.5-9B, Qwen3.8-27B:
  - Qwen3.5-4B:  D=2560 (20 x 128), FFN=9216  (36 x 256), FullO=4096 (2^12)
  - Qwen3.5-9B:  D=4096 (2^12),     FFN=12288 (12 x 1024 / 48 x 256)
  - Qwen3.8-27B: D=5120 (20 x 256), FFN=17408 (68 x 256), FullO=6144 (24 x 256 = 12 x 512)
  - Hermes-70B:  D=8192 (2^13),     FFN=28672 (28 x 1024)
================================================================================
"""
from __future__ import annotations

import math
import numpy as np


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for d in range(2, int(math.isqrt(n)) + 1):
        if n % d == 0:
            return False
    return True


def legendre_symbol(a: int, p: int) -> int:
    a %= p
    if a == 0:
        return 0
    r = pow(a, (p - 1) // 2, p)
    return 1 if r == 1 else -1


def sylvester_hadamard(n: int) -> np.ndarray:
    """Exact Sylvester-Walsh Hadamard H_n for n = 2^k, entries in {-1, +1} (float64)."""
    assert n >= 1 and (n & (n - 1)) == 0, f"n={n} is not a power of 2"
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def paley_type1_hadamard(n: int) -> np.ndarray:
    """
    Paley Type I construction for n = p + 1 where p is an odd prime with p == 3 (mod 4).
    Produces exact {+1, -1} matrix H of order n with H @ H.T == n * I.
    Works for n in {4, 8, 12, 20, 24, 32, 44, 48, 60, 68, 72, 80, 84, 104, 108, ...}.
    """
    p = n - 1
    assert p >= 3 and is_prime(p) and (p % 4 == 3), f"Paley I requires prime p=n-1 == 3 mod 4 (got p={p})"
    # Jacobsthal matrix Q_{ij} = chi((i - j) mod p)
    Q = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(p):
            Q[i, j] = float(legendre_symbol(i - j, p))
    # H = [[1, 1^T], [1, Q - I]]
    # Check: Q^T=-Q, QJ=0, QQ^T=pI-J => (Q-I)(Q-I)^T = (p+1)I - J, row_sum(Q-I)=-1 => H H^T = (p+1) I!
    H = np.empty((n, n), dtype=np.float64)
    H[0, :] = 1.0
    H[1:, 0] = 1.0
    H[1:, 1:] = Q - np.eye(p, dtype=np.float64)
    return H


def paley_type2_prime_power_hadamard(n: int) -> np.ndarray:
    """
    Generalized Paley Type II construction for n = 2*(q + 1) where q = p^k is an ODD
    prime OR prime power with q == 1 (mod 4):
      - q = 9  = 3^2 (finite field F_9 = F_3[j]/(j^2+1)) -> n = 20
      - q = 5, 13, 17, 29, 37 -> n = 12, 28, 36, 60, 76 (prime Paley II)
      - q = 25 = 5^2 -> n = 52; q = 49 = 7^2 -> n = 100!
    Produces 100% SYMMETRIC, TRACELESS, INVOLUTORY {+1, -1} Hadamard H of order n:
      H == H.T,  H @ H == n * I,  Tr(H) == 0  (exact Forward === Inverse!).
    """
    assert n % 2 == 0
    q = n // 2 - 1
    assert q >= 5 and (q % 4 == 1), f"Paley II requires q = n/2 - 1 == 1 mod 4 (got q={q})"

    if is_prime(q):
        Q = np.zeros((q, q), dtype=np.float64)
        for i in range(q):
            for j in range(q):
                Q[i, j] = float(legendre_symbol(i - j, q))
    else:
        # Check exact odd prime square q = p^2 (e.g. p=3 -> q=9 for n=20; p=5 -> q=25 for n=52; p=7 -> q=49 for n=100)
        p = int(math.isqrt(q))
        if not (p * p == q and p >= 3 and is_prime(p)):
            raise ValueError(f"Unsupported prime power q={q} for n={n}")
        # Construct F_{p^2} = F_p[u] / (u^2 - non_res), find a quadratic non-residue c in F_p
        non_res = next(c for c in range(1, p) if legendre_symbol(c, p) == -1)
        elts = [(a, b) for a in range(p) for b in range(p)]
        squares = set()
        for a, b in elts:
            if a == 0 and b == 0:
                continue
            re2 = (a * a + non_res * b * b) % p
            im2 = (2 * a * b) % p
            squares.add((re2, im2))
        Q = np.zeros((q, q), dtype=np.float64)
        for u_i in range(q):
            for v_i in range(q):
                if u_i == v_i:
                    continue
                da = (elts[u_i][0] - elts[v_i][0]) % p
                db = (elts[u_i][1] - elts[v_i][1]) % p
                Q[u_i, v_i] = 1.0 if (da, db) in squares else -1.0

    m = q + 1
    S = np.zeros((m, m), dtype=np.float64)
    S[0, 1:] = 1.0
    S[1:, 0] = 1.0
    S[1:, 1:] = Q
    A = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
    B = np.array([[1.0, -1.0], [-1.0, -1.0]], dtype=np.float64)
    return np.kron(S, A) + np.kron(np.eye(m, dtype=np.float64), B)


def paley_type2_hadamard(n: int) -> np.ndarray:
    return paley_type2_prime_power_hadamard(n)


def _can_build_symmetric_hadamard(n: int) -> bool:
    if n == 1 or (n & (n - 1)) == 0:
        return True
    if (n % 2 == 0) and ((n // 2 - 1) >= 5) and (((n // 2 - 1) % 4) == 1):
        q = n // 2 - 1
        p_rt = int(math.isqrt(q))
        if is_prime(q) or (p_rt * p_rt == q and is_prime(p_rt)):
            return True
    if n % 2 == 0:
        return _can_build_symmetric_hadamard(n // 2)
    return False


def build_hadamard_base(n: int) -> np.ndarray:
    """
    Build exact {+1, -1} Hadamard matrix of order n (H @ H.T == n * I).
    Always prefer symmetric traceless involutory constructions
    (Sylvester, Generalized Prime-Power Paley II including n=20 over F_9, and
    H_2 ⊗ H_{n/2} for n=24,48,72,80: H == H.T, H^2 == n*I, Tr(H) == 0) BEFORE
    falling back to skew-symmetric Paley I (where H != H.T).
    """
    if n == 1:
        return np.array([[1.0]], dtype=np.float64)
    if (n & (n - 1)) == 0:
        return sylvester_hadamard(n)
    if (n % 2 == 0) and ((n // 2 - 1) >= 5) and (((n // 2 - 1) % 4) == 1):
        q = n // 2 - 1
        p_rt = int(math.isqrt(q))
        if is_prime(q) or (p_rt * p_rt == q and is_prime(p_rt)):
            return paley_type2_prime_power_hadamard(n)
    if (n % 2 == 0) and _can_build_symmetric_hadamard(n // 2):
        H_sub = build_hadamard_base(n // 2)
        H2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
        return np.kron(H2, H_sub)
    if is_prime(n - 1) and ((n - 1) % 4 == 3):
        return paley_type1_hadamard(n)
    if n % 2 == 0:
        H_sub = build_hadamard_base(n // 2)
        H2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
        return np.kron(H2, H_sub)
    raise ValueError(f"No built-in Hadamard construction for order n={n}")


def factor_hadamard_dim(N: int) -> tuple[int, int]:
    """
    Factor dimension N into (m, p2) where p2 is a power of 2 and m is a valid
    Hadamard order (typically m in {1, 12, 20, 24, 28, 36, 48, 68, ...}),
    maximizing p2 for fastest FWHT + smallest dense base H_m.
    """
    if (N & (N - 1)) == 0:
        return 1, N
    # Extract maximal power of 2 first, then give factors of 2 to m until m % 4 == 0
    tz = (N & -N).bit_length() - 1
    odd = N >> tz
    assert tz >= 2, f"N={N} must be divisible by 4 for a Hadamard factorization"
    m = odd * 4
    p2 = 1 << (tz - 2)
    # Verify m has a construction; if not, double m (e.g. if m=52 not built-in, check)
    while p2 >= 1:
        try:
            _ = build_hadamard_base(m)
            return m, p2
        except ValueError:
            m *= 2
            p2 //= 2
    raise ValueError(f"Could not find Hadamard Kronecker factorization for N={N}")


def apply_kronecker_hadamard_np(X: np.ndarray, H_m_norm: np.ndarray, H_p2_norm: np.ndarray, signs: np.ndarray | None = None) -> np.ndarray:
    """
    Apply X @ Q^T where Q = (H_m_norm ⊗ H_p2_norm) @ diag(signs) along the last axis N = m * p2
    WITHOUT materializing the N x N matrix!
    Exact mathematical identity:
      vec_row(X_2d @ H_p2^T) followed by H_m @ ... == X @ (H_m ⊗ H_p2)^T.
    """
    orig_shape = X.shape
    m = H_m_norm.shape[0]
    p2 = H_p2_norm.shape[0]
    N = m * p2
    assert orig_shape[-1] == N
    Y = X.reshape(-1, N)
    if signs is not None:
        Y = Y * signs[None, :]
    # Reshape to (B, m, p2):
    # First apply H_p2 along last dim (p2), then H_m along middle dim (m)!
    Y3 = Y.reshape(-1, m, p2)
    Y3 = np.matmul(Y3, H_p2_norm.T)  # (B, m, p2)
    if m > 1:
        # Contract H_m over axis 1: out[b, i, j] = sum_k H_m[i, k] * Y3[b, k, j]
        Y3 = np.einsum("ik,bkj->bij", H_m_norm, Y3)
    return Y3.reshape(orig_shape)


def build_orthogonal_matrix(N: int, kind: str = "rht1", seed: int = 20261202) -> np.ndarray:
    """
    Build dense N x N orthonormal matrix Q (Q @ Q.T == I, float32) for offline weight fusion:
      - 'block64':  I_{N/64} ⊗ (H_64 / 8)           [current SPH v3.2/v3.3]
      - 'block64_s': I_{N/64} ⊗ (H_64 / 8) @ D_s    [block H_64 + Rademacher signs]
      - 'h_full':   (H_m ⊗ H_p2) / sqrt(N)          [pure non-power-of-2 Hadamard, no signs]
      - 'rht1':     (H_m ⊗ H_p2) / sqrt(N) @ D_s1   [1-round Randomized NP2 Hadamard]
      - 'rht2':     H_full @ D_s2 @ H_full @ D_s1   [2-round Randomized NP2 Hadamard (QuIP#)]
      - 'haar':     QR Haar-random orthogonal Q     [dense theoretical ceiling]
    """
    rng = np.random.default_rng(seed)
    if kind in ("block64", "block64_s"):
        assert N % 64 == 0
        H64 = sylvester_hadamard(64) / 8.0
        Q = np.kron(np.eye(N // 64, dtype=np.float64), H64)
        if kind == "block64_s":
            s = rng.choice([-1.0, 1.0], size=N)
            Q = Q * s[None, :]
        return Q.astype(np.float32)

    if kind == "haar":
        G = rng.standard_normal((N, N), dtype=np.float64)
        Q, R = np.linalg.qr(G)
        d = np.sign(np.diag(R))
        d[d == 0] = 1.0
        Q = Q * d[None, :]
        return Q.astype(np.float32)

    m, p2 = factor_hadamard_dim(N)
    Hm = build_hadamard_base(m) / math.sqrt(m)
    Hp = sylvester_hadamard(p2) / math.sqrt(p2)
    H = np.kron(Hm, Hp)  # exact N x N orthonormal
    if kind == "h_full":
        return H.astype(np.float32)
    if kind == "rht1":
        s1 = rng.choice([-1.0, 1.0], size=N)
        return (H * s1[None, :]).astype(np.float32)
    if kind == "rht2":
        s1 = rng.choice([-1.0, 1.0], size=N)
        s2 = rng.choice([-1.0, 1.0], size=N)
        # Apply H @ diag(s2) @ H @ diag(s1) fast using Kronecker apply!
        Q1 = H * s1[None, :]
        Q2 = apply_kronecker_hadamard_np(Q1.T, Hm, Hp, signs=s2).T
        return Q2.astype(np.float32)
    raise ValueError(f"Unknown kind={kind}")


def self_test() -> None:
    print("=== VERIFYING EXACT NON-POWER-OF-2 HADAMARD ORDERS ===")
    for n in [12, 20, 24, 28, 36, 44, 48, 60, 68, 72, 80, 128, 256]:
        H = build_hadamard_base(n)
        vals = set(np.unique(H).tolist())
        err = float(np.max(np.abs(H @ H.T - n * np.eye(n))))
        assert vals <= {-1.0, 1.0}, f"Non +-1 entries in H_{n}: {vals}"
        assert err < 1e-11, f"Orthogonality error in H_{n}: {err}"
        print(f"  H_{n:3d}: PASS (entries={{-1,+1}}, max|H H^T - nI| = {err:.2e})")

    print("\n=== VERIFYING QWEN / LLAMA DIMENSIONS (KRONECKER FACTORIZATION + FAST APPLY) ===")
    dims = [
        ("Qwen3.5-4B D_MODEL", 2560),
        ("Qwen3.5-4B D_FFN", 9216),
        ("Qwen3.5-9B D_FFN", 12288),
        ("Qwen3.8-27B D_MODEL", 5120),
        ("Qwen3.8-27B FULL_O", 6144),
        ("Qwen3.8-27B D_FFN", 17408),
        ("Hermes-70B D_FFN", 28672),
    ]
    rng = np.random.default_rng(7)
    for label, N in dims:
        m, p2 = factor_hadamard_dim(N)
        Hm = build_hadamard_base(m) / math.sqrt(m)
        Hp = sylvester_hadamard(p2) / math.sqrt(p2)
        s = rng.choice([-1.0, 1.0], size=N)
        x = rng.standard_normal((4, N))
        y = apply_kronecker_hadamard_np(x, Hm, Hp, signs=s)
        # Invert: Q^T = diag(s) @ (Hm^T ⊗ Hp^T)
        y_inv = apply_kronecker_hadamard_np(y, Hm.T, Hp.T, signs=None) * s[None, :]
        rec_err = float(np.max(np.abs(y_inv - x)))
        norm_err = float(np.max(np.abs(np.linalg.norm(y, axis=-1) - np.linalg.norm(x, axis=-1))))
        assert rec_err < 1e-12 and norm_err < 1e-12
        # For N <= 5120 also verify against dense matrix Q
        dense_msg = ""
        if N <= 5120:
            Q = build_orthogonal_matrix(N, "rht1", seed=99).astype(np.float64)
            q_err = float(np.max(np.abs(Q @ Q.T - np.eye(N))))
            Q2 = build_orthogonal_matrix(N, "rht2", seed=99).astype(np.float64)
            q2_err = float(np.max(np.abs(Q2 @ Q2.T - np.eye(N))))
            dense_msg = f" | dense rht1_err={q_err:.1e}, rht2_err={q2_err:.1e}"
        print(f"  {label:22s} N={N:5d} = H_{m:2d} ⊗ H_{p2:4d} | inv_err={rec_err:.1e}, norm_err={norm_err:.1e}{dense_msg}")
    print("\n[ALL HADAMARD NP2 SELF-TESTS PASSED 100%]")


if __name__ == "__main__":
    self_test()
