"""Held-out targets as in the paper (Appendix F), ported from ``run_real_xps.py``.

* ``quantile_bins``: the quartile targets of the experiments (age, ink mass, brightness, ...).
* ``witness_targets``: for each subgroup fraction f, the decision on the subgroup hidden by
  Z_A(f) and a decoy elsewhere that follows the subgroup's class law, drawn at random
  (randomised witness) or computed as the quantile of a 64-bit hash of the raw input
  (deterministic witness, Proposition 4).
"""
from __future__ import annotations

import hashlib

import numpy as np

__all__ = ["quantile_bins", "witness_targets"]


def quantile_bins(v, q: int = 4) -> np.ndarray:
    """Quantile bins of a numerical variable (quartiles by default)."""
    v = np.asarray(v, float)
    edges = np.quantile(v, np.linspace(0, 1, q + 1)[1:-1])
    return np.searchsorted(edges, v, side="right")


def witness_targets(y, hide_score, raw, seed=0, fractions=(0.2, 0.4, 0.6)) -> dict:
    """Randomised (``witness_f{f}``) and deterministic (``dwitness_f{f}``) witness targets.

    ``y``: decision labels; ``hide_score``: the score whose lowest fraction f is hidden by
    Z_A(f); ``raw``: the raw inputs (one row per record) whose bytes are hashed."""
    y = np.asarray(y).astype(int)
    hide_score = np.asarray(hide_score, float)
    raw = np.asarray(raw).reshape(len(y), -1)
    rng = np.random.default_rng(30_000 + seed)
    m = int(y.max()) + 1
    u = np.array([int.from_bytes(hashlib.blake2b(np.ascontiguousarray(r).tobytes(), digest_size=8).digest(),
                                 "little") / 2 ** 64 for r in raw])
    out = {}
    for f in fractions:
        sub = hide_score <= np.quantile(hide_score, f)
        Q = np.bincount(y[sub], minlength=m) / sub.sum()
        out[f"witness_f{f}"] = np.where(sub, y, rng.choice(m, size=len(y), p=Q))
        out[f"dwitness_f{f}"] = np.where(sub, y, np.minimum(np.searchsorted(np.cumsum(Q), u, side="right"), m - 1))
    return out
