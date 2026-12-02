"""Equivalence of the content-walk Kalman filter: the full two-state filter (drift d + content c, each a random walk, observation y = d + c + e)
matches 'a scalar filter on the level l = d + c times omega = a/(a+b)' step by step (P_0 = 0). numpy only, no GPU.
Usage: python -m tests.test_content_walk
"""
from __future__ import annotations

import numpy as np


def two_state(y, a, b, beta):
    s, P = np.zeros(2), np.zeros((2, 2))
    Q, H = np.diag([a, b]), np.ones((1, 2))
    out = []
    for yt in y:
        Pm = P + Q
        S = float((H @ Pm @ H.T)[0, 0]) + beta
        K = (Pm @ H.T)[:, 0] / S
        s = s + K * (yt - s.sum())
        P = (np.eye(2) - np.outer(K, H)) @ Pm
        out.append(s[0])
    return np.array(out)


def scalar_split(y, a, b, beta):
    z, p, out = 0.0, 0.0, []
    for yt in y:
        pm = p + a + b
        k = pm / (pm + beta)
        z = z + k * (yt - z)
        p = (1 - k) * pm
        out.append(a / (a + b) * z)
    return np.array(out)


def main():
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        a, b, beta = 10 ** rng.uniform(-4, 1), 10 ** rng.uniform(-4, 1), 10 ** rng.uniform(-1, 1)
        y = np.cumsum(rng.normal(size=300)) * 0.1 + rng.normal(size=300)
        d1, d2 = two_state(y, a, b, beta), scalar_split(y, a, b, beta)
        worst = max(worst, np.abs(d1 - d2).max() / (np.abs(d1).max() + 1e-12))
    print(f"max relative |Δ| over 200 random (a, b, β, y): {worst:.2e}")
    assert worst < 1e-9


if __name__ == "__main__":
    main()
