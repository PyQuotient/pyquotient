"""Exact information quantities on discrete distributions (natural logarithms)."""
from __future__ import annotations

import numpy as np

__all__ = ["entropy", "binary_entropy", "mutual_information", "guess_probability", "encode"]


def entropy(p) -> float:
    """Shannon entropy of a probability vector (normalised here)."""
    p = np.asarray(p, float).ravel()
    p = p / p.sum()
    nz = p > 0
    return float(-(p[nz] * np.log(p[nz])).sum())


def binary_entropy(x: float) -> float:
    return 0.0 if x <= 0 or x >= 1 else entropy([x, 1 - x])


def mutual_information(joint) -> float:
    """I(A;B) for a joint probability table ``joint[a, b]``."""
    j = np.asarray(joint, float)
    j = j / j.sum()
    a, b = j.sum(1, keepdims=True), j.sum(0, keepdims=True)
    nz = j > 0
    return float((j[nz] * np.log(j[nz] / (a @ b)[nz])).sum())


def guess_probability(joint) -> float:
    """Bayes success probability of guessing A from B: P_g(A | B) = sum_b max_a P(a, b)."""
    j = np.asarray(joint, float)
    j = j / j.sum()
    return float(j.max(0).sum())


def encode(values) -> np.ndarray:
    """Integer codes 0..k-1 for discrete values (rows of a 2-D array are single symbols)."""
    v = np.asarray(values)
    if v.ndim == 1:
        return np.unique(v, return_inverse=True)[1].ravel()
    return np.unique(np.ascontiguousarray(v.reshape(len(v), -1)), axis=0, return_inverse=True)[1].ravel()
