"""The price of universality: closed forms and bounds from the theory.

Notation (paper, Appendix A): ``w[k]`` decision-class masses, ``posteriors[k]`` the
distinct decision distributions P(Y | pi = k), I = I(X;Y).

* Theorem 2 (all or nothing): collapse thresholds against all encoders.
* Theorem 3 (tolerating leakage): two-sided bounds on U*_eps(tau).
* Theorem 4 (multiclass): collapse threshold against codes of the quotient.
* Theorem 5 (binary): exact U*_pi(tau).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .info import entropy

__all__ = [
    "decision_information", "kappa", "lipschitz_constant", "quotient_error_bound",
    "tolerance_bounds", "merge_gaps", "multiclass_collapse_threshold",
    "all_encoders_collapse_fraction", "binary_price", "collapse_table",
]


def _norm(w):
    w = np.asarray(w, float)
    return w / w.sum()


def _deterministic(posteriors):
    P = np.asarray(posteriors, float)
    return P, bool(np.all(np.isclose(P.max(1), 1.0)))


def decision_information(w, posteriors=None) -> float:
    """I = I(X;Y) = I(pi;Y). With ``posteriors=None`` labels are deterministic: I = H(w)."""
    w = _norm(w)
    if posteriors is None:
        return entropy(w)
    P = np.asarray(posteriors, float)
    PY = w @ P
    return float(sum(wk * _kl(pk, PY) for wk, pk in zip(w, P)))


def _kl(p, q):
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / q[nz])).sum())


def _js(q, P):
    """Jensen-Shannon divergence of the rows of P with weights q."""
    return entropy(q @ P) - float(sum(qk * entropy(pk) for qk, pk in zip(q, P) if qk > 0))


def kappa(posteriors) -> float:
    """kappa = min over subsets T (|T| >= 2) of JS_{u_T}(p) / (1 - 1/|T|) (Theorem 3).
    Equals 2 log 2 for deterministic labels. Exponential in m: exact up to m ~ 16."""
    P, det = _deterministic(posteriors)
    if det:
        return 2 * np.log(2)
    m = len(P)
    best = np.inf
    for size in range(2, m + 1):
        for T in combinations(range(m), size):
            u = np.zeros(m)
            u[list(T)] = 1 / size
            best = min(best, _js(u, P) / (1 - 1 / size))
    return float(best)


def lipschitz_constant(w, posteriors=None) -> float:
    """L = max_k D(p_k || P_Y) / (2 min_k w_k) (Theorem 3, upper bound)."""
    w = _norm(w)
    P = np.eye(len(w)) if posteriors is None else np.asarray(posteriors, float)
    PY = w @ P
    return max(_kl(pk, PY) for pk in P) / (2 * w.min())


def quotient_error_bound(utility: float, I: float, kappa_value: float) -> float:
    """From any release of utility ``utility``, the Bayes guess of the quotient errs with
    probability at most (I - utility) / kappa (key inequality of Theorem 3)."""
    return float(min(1.0, max(0.0, (I - utility) / kappa_value)))


def tolerance_bounds(tau: float, eps: float, w, posteriors=None, e_min: float | None = None) -> dict:
    """Bounds on U*_eps(tau), the best utility of an eps-universally safe release
    (Theorem 3). ``lower`` holds for every task; ``upper`` assumes inputs continuous
    within each decision class (then e_min = 1 - tau/I) or a subgroup with the given
    ``e_min``."""
    w = _norm(w)
    P = np.eye(len(w)) if posteriors is None else np.asarray(posteriors, float)
    I = decision_information(w, P)
    if not 0 <= tau < I:
        raise ValueError("tau must lie in [0, I)")
    k = kappa(P)
    L = lipschitz_constant(w, P)
    lower = min(I, k * eps / (1 - tau / I))
    e = 1 - tau / I if e_min is None else e_min
    upper = min(I, L * eps * (8 / e + 4))
    return dict(I=I, tau=tau, eps=eps, kappa=k, L=L, lower=lower, upper=upper)


def merge_gaps(w, posteriors=None) -> np.ndarray:
    """Delta_ij = I - I(c_ij(pi); Y): utility lost by merging classes i and j (Theorem 4)."""
    w = _norm(w)
    m = len(w)
    P = np.eye(m) if posteriors is None else np.asarray(posteriors, float)
    D = np.full((m, m), np.nan)
    for i, j in combinations(range(m), 2):
        s = w[i] + w[j]
        rho = w[i] / s
        D[i, j] = D[j, i] = s * _js(np.array([rho, 1 - rho]), P[[i, j]])
    return D


def multiclass_collapse_threshold(w, posteriors=None) -> dict:
    """With m >= 3 classes, U*_pi(tau) = 0 for every tau below V_max >= I - min Delta_ij
    (Theorem 4). Returns that guaranteed threshold, absolute and as a fraction of I."""
    w = _norm(w)
    if len(w) < 3:
        raise ValueError("Theorem 4 needs m >= 3 decision classes; use binary_price for m = 2")
    I = decision_information(w, posteriors)
    D = merge_gaps(w, posteriors)
    t = I - np.nanmin(D)
    return dict(I=I, min_merge_gap=float(np.nanmin(D)), threshold=float(t), fraction=float(t / I))


def all_encoders_collapse_fraction(class_counts) -> float:
    """On n equally likely records with deterministic labels, U*(tau) = 0 for every tau
    up to this fraction of I: 1 - m log m / (n I) (Theorem 2c)."""
    c = np.asarray(class_counts, float)
    n, m = c.sum(), len(c)
    return float(1 - m * np.log(m) / (n * entropy(c)))


# ------------------------------------------------------------------ binary (Theorem 5)
def _binary_phi(p0, p1, w0):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    PY = w0 * p0 + (1 - w0) * p1

    def phi(q):
        q = np.atleast_1d(np.asarray(q, float))
        r = np.outer(q, p0) + np.outer(1 - q, p1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(r > 0, r * np.log(r / PY), 0.0)
        return t.sum(1)
    I = float(w0 * phi(1.0)[0] + (1 - w0) * phi(0.0)[0])
    return phi, I


def _h_tau(t, w, phi, I, tau):
    t = np.asarray(t, float)
    h = np.empty_like(t)
    hi = t >= w
    th = t[hi]
    with np.errstate(divide="ignore", invalid="ignore"):
        U0 = np.where(th > 0, (1 - w / th) * phi(0.0)[0] + (w / th) * phi(th), 0.0)
    h[hi] = w * (1 - th) * np.clip(tau - U0, 0, None) / np.maximum(I - U0, 1e-300)
    tl = t[~hi]
    U1 = ((1 - w) / (1 - tl)) * phi(tl) + ((w - tl) / (1 - tl)) * phi(1.0)[0]
    h[~hi] = (w - tl) + tl * (1 - w) * np.clip(tau - U1, 0, None) / np.maximum(I - U1, 1e-300)
    return h


def _lower_hull(x, y):
    pts = []
    for p in zip(x, y):
        while len(pts) >= 2 and ((pts[-1][0] - pts[-2][0]) * (p[1] - pts[-2][1])
                                 - (pts[-1][1] - pts[-2][1]) * (p[0] - pts[-2][0])) <= 0:
            pts.pop()
        pts.append(p)
    return np.array(pts)


def binary_price(tau: float, w0: float, p0=(1.0, 0.0), p1=(0.0, 1.0), grid: int = 4001) -> dict:
    """Exact U*_pi(tau) for a binary decision (Theorem 5), computed from the meet mu_tau,
    the law whose potential is the lower convex envelope of h_tau.

    ``w0`` is the mass of the class whose decision distribution is ``p0``. Defaults are
    deterministic labels. Returns the utility, the price tau - U*, and the meet's atoms."""
    phi, I = _binary_phi(p0, p1, w0)
    if not 0 < tau < I:
        raise ValueError("tau must lie strictly between 0 and I")
    t = np.linspace(0, 1, grid)
    H = _lower_hull(t, _h_tau(t, w0, phi, I, tau))
    slopes = np.diff(H[:, 1]) / np.diff(H[:, 0])
    left = np.concatenate([[-1.0], slopes])
    right = np.concatenate([slopes, [0.0]])
    mass = right - left
    keep = mass > 1e-12
    atoms, mass = H[keep, 0], mass[keep]
    U = float((mass * phi(atoms)).sum())
    return dict(I=I, tau=tau, utility=U, price=tau - U, ratio=U / tau, atoms=atoms, masses=mass)


def collapse_table(counts: dict) -> list:
    """Table 3 of the paper for any datasets given as ``{name: class_counts}``
    (deterministic labels, equally likely records)."""
    rows = []
    for name, c in counts.items():
        c = np.asarray(c, float)
        w = c / c.sum()
        m = len(c)
        I = entropy(w)
        D = merge_gaps(w)
        row = dict(dataset=name, n=int(c.sum()), m=m, I=I, min_merge_gap=float(np.nanmin(D)),
                   collapse_all_fraction=all_encoders_collapse_fraction(c))
        if m >= 3:
            row.update(collapse_pi_fraction=float((I - np.nanmin(D)) / I), U_pi_over_tau_at_half=0.0)
        else:
            r = binary_price(0.5 * I, w[0])
            row.update(collapse_pi_fraction=None, U_pi_over_tau_at_half=r["ratio"])
        rows.append(row)
    return rows

