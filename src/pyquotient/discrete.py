"""Exact computations when the input space is finite and the distributions are known.

A *channel* is a row-stochastic matrix ``C[x, z] = P(Z = z | X = x)``: a release
(or an attribute) computed from the input. Every comparison here is exact up to
linear-programming tolerance; nothing is estimated.

Paper correspondence: Proposition 1 (Blackwell), the quotient, Theorem 1 (erasure and
noisy releases), Theorem 2 (subgroup release Z_A), Le Cam deficiency (Appendix A).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq, linprog

from .info import guess_probability, mutual_information

__all__ = ["DiscreteTask", "deficiency", "is_garbling", "compare_releases", "joint_from_channel"]


def _check_channel(C, n):
    C = np.asarray(C, float)
    if C.ndim != 2 or C.shape[0] != n:
        raise ValueError(f"channel must have shape ({n}, k), got {C.shape}")
    if np.any(C < -1e-12) or not np.allclose(C.sum(1), 1, atol=1e-8):
        raise ValueError("channel rows must be probability vectors")
    return np.clip(C, 0, None)


def joint_from_channel(px, A, B):
    """Joint table P(a, b) of two releases computed independently from the same input."""
    px = np.asarray(px, float)
    return (px[:, None, None] * np.asarray(A)[:, :, None] * np.asarray(B)[:, None, :]).sum(0)


def deficiency(px, source, target) -> float:
    """Le Cam deficiency delta(source -> target) = min_K sum_x P(x) TV(K o source_x, target_x).

    It is 0 iff ``target`` can be simulated (garbled) from ``source`` on the support
    of ``px``. Every attacker of every attribute gains at most this much success
    probability on ``target`` compared with ``source`` (paper, Lemma op)."""
    px = np.asarray(px, float)
    n = len(px)
    S = _check_channel(source, n)
    T = _check_channel(target, n)
    a, b = S.shape[1], T.shape[1]
    nK, nT = a * b, n * b
    # variables: K (a x b, row-stochastic), t (n x b) >= |S K - T|
    c = np.concatenate([np.zeros(nK), np.repeat(px, b) / 2])
    A_ub, b_ub = [], []
    for x in range(n):
        for z in range(b):
            for sg in (1.0, -1.0):
                v = np.zeros(nK + nT)
                v[np.arange(a) * b + z] = sg * S[x]
                v[nK + x * b + z] = -1.0
                A_ub.append(v)
                b_ub.append(sg * T[x, z])
    A_eq = np.zeros((a, nK + nT))
    for r in range(a):
        A_eq[r, r * b:(r + 1) * b] = 1.0
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=A_eq, b_eq=np.ones(a),
                  bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(f"deficiency LP failed: {res.message}")
    return float(max(res.fun, 0.0))


def is_garbling(px, source, target, tol: float = 1e-9) -> bool:
    """True if ``target`` can be simulated from ``source`` (Blackwell: then ``target``
    is at least as private as ``source`` for every attribute and every attacker)."""
    return deficiency(px, source, target) <= tol


def compare_releases(px, A, B, tol: float = 1e-9) -> str:
    """Universal ordering of two releases (Proposition 1).

    Returns ``"equivalent"``, ``"A safer"`` (A simulable from B), ``"B safer"``, or
    ``"incomparable"`` (each one leaks more than the other on some attribute)."""
    a_from_b = is_garbling(px, B, A, tol)
    b_from_a = is_garbling(px, A, B, tol)
    if a_from_b and b_from_a:
        return "equivalent"
    if a_from_b:
        return "A safer"
    if b_from_a:
        return "B safer"
    return "incomparable"


@dataclass
class DiscreteTask:
    """A task on a finite input space: ``px[x] = P(X = x)`` and
    ``p_y_given_x[x, y] = P(Y = y | X = x)``.

    Attributes computed at construction: ``quotient`` (class index of every input),
    ``m`` (number of decision classes), ``w`` (class masses), ``posteriors`` (the
    distinct decision distributions) and ``I`` = I(X;Y)."""

    px: np.ndarray
    p_y_given_x: np.ndarray
    tol: float = 1e-10
    quotient: np.ndarray = field(init=False)
    posteriors: np.ndarray = field(init=False)
    w: np.ndarray = field(init=False)
    m: int = field(init=False)
    I: float = field(init=False)

    def __post_init__(self):
        self.px = np.asarray(self.px, float)
        self.px = self.px / self.px.sum()
        self.p_y_given_x = _check_channel(self.p_y_given_x, len(self.px))
        cls = -np.ones(len(self.px), int)
        reps = []
        for x, row in enumerate(self.p_y_given_x):
            for k, r in enumerate(reps):
                if np.abs(row - r).max() <= self.tol:
                    cls[x] = k
                    break
            else:
                cls[x] = len(reps)
                reps.append(row)
        self.quotient = cls
        self.posteriors = np.array(reps)
        self.m = len(reps)
        self.w = np.bincount(cls, weights=self.px, minlength=self.m)
        self.I = self.utility(self.quotient_channel())

    # ---------------------------------------------------------------- releases
    @property
    def n(self) -> int:
        return len(self.px)

    def quotient_channel(self) -> np.ndarray:
        """The quotient pi_Y: minimal sufficient release (Theorem 1a)."""
        return np.eye(self.m)[self.quotient]

    def erasure_channel(self, p: float) -> np.ndarray:
        """E: reveals the quotient with probability p, a blank (last symbol) otherwise.
        Utility p * I."""
        C = np.zeros((self.n, self.m + 1))
        C[np.arange(self.n), self.quotient] = p
        C[:, self.m] = 1 - p
        return C

    def noisy_channel(self, d: float) -> np.ndarray:
        """N: the quotient through (1-d) Id + d Uniform."""
        K = (1 - d) * np.eye(self.m) + d / self.m
        return self.quotient_channel() @ K

    def noisy_channel_for_utility(self, tau: float) -> np.ndarray:
        """N tuned so that I(N;Y) = tau (Theorem 1b)."""
        if not 0 < tau < self.I:
            raise ValueError("tau must lie strictly between 0 and I")
        d = brentq(lambda d: self.utility(self.noisy_channel(d)) - tau, 0.0, 1.0)
        return self.noisy_channel(d)

    def subgroup_channel(self, in_A) -> np.ndarray:
        """Z_A: reveals the quotient on the subgroup A, a blank elsewhere (Theorem 2)."""
        in_A = np.asarray(in_A, bool)
        C = np.zeros((self.n, self.m + 1))
        C[np.arange(self.n), np.where(in_A, self.quotient, self.m)] = 1.0
        return C

    # ---------------------------------------------------------------- measures
    def utility(self, C) -> float:
        """I(Z;Y) of a release given by its channel."""
        C = _check_channel(C, self.n)
        return mutual_information(joint_from_channel(self.px, C, self.p_y_given_x))

    def leakage(self, C, attribute) -> float:
        """I(Z;S) for a release C and an attribute channel P(S | X)."""
        return mutual_information(joint_from_channel(self.px, _check_channel(C, self.n),
                                                     _check_channel(attribute, self.n)))

    def guess(self, C, attribute) -> float:
        """Bayes success probability of guessing the attribute from the release."""
        return guess_probability(joint_from_channel(self.px, _check_channel(attribute, self.n),
                                                    _check_channel(C, self.n)))

    def is_sufficient(self, C, tol: float = 1e-9) -> bool:
        return self.utility(C) >= self.I - tol

    def deficiency(self, source, target) -> float:
        return deficiency(self.px, source, target)

    def compare(self, A, B) -> str:
        return compare_releases(self.px, A, B)

    def universally_safe_among(self, candidate, releases, tol: float = 1e-9) -> bool:
        """True if ``candidate`` can be simulated from every release in ``releases``
        (Definition 1): then it is at least as private as each, for every attribute."""
        return all(is_garbling(self.px, R, candidate, tol) for R in releases)
