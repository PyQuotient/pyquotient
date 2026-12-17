"""Certificates of the paper, computed without any attacker.

* Proposition 2(a): a deterministic release c with |c| cells satisfies, for every attribute S,
  P_g(S | c) <= |c| max_s P(S = s); re-identifying one of n equally likely records succeeds
  with probability at most |c| / n.
* Proposition 2(c): the maximal leakage of c is log |c|.
* Appendix I: for a deterministic release, the exact Bayes re-identification rate of an
  attacker who knows the release mechanism is the number of distinct released values in
  the gallery divided by n.
* Proposition 3: a learned release that coincides with an injective relabelling of the
  quotient except with probability eta satisfies P_g(S | c_hat) <= P_g(S | Z) + eta for every
  sufficient Z and every S; with deterministic labels eta is the error rate of the predicted
  label, and the utility is at least I - 2 eta log|Y| - (1 + eta) h(eta / (1 + eta)).
"""
from __future__ import annotations

import numpy as np

from .info import binary_entropy, encode

__all__ = ["cells", "cell_certificate", "reid_bound", "reid_bayes_rate", "maximal_leakage",
           "learned_quotient_eta", "learned_quotient_utility_bound"]


def cells(codes) -> int:
    """|c|: number of distinct values (cells) taken by a deterministic release."""
    return int(encode(codes).max() + 1)


def cell_certificate(codes, attribute) -> float:
    """Proposition 2(a): upper bound |c| max_s P(S = s) on the success of any attacker
    guessing ``attribute`` from the deterministic release ``codes`` (same records)."""
    s = encode(attribute)
    return float(min(1.0, cells(codes) * np.bincount(s).max() / len(s)))


def reid_bound(codes) -> float:
    """Proposition 2(a): re-identification among the n records of ``codes`` is at most |c| / n."""
    return float(min(1.0, cells(codes) / len(codes)))


def reid_bayes_rate(codes) -> float:
    """Appendix I: exact Bayes re-identification rate of a deterministic release in a gallery
    of n equally likely records: number of distinct released values / n."""
    return float(cells(codes) / len(codes))


def maximal_leakage(codes) -> float:
    """Proposition 2(c): maximal leakage log |c| (nats)."""
    return float(np.log(cells(codes)))


def learned_quotient_eta(predicted_label, label) -> float:
    """Proposition 3 with deterministic labels and phi = id: eta is the classification error
    rate of the predicted label."""
    return float(np.mean(np.asarray(predicted_label) != np.asarray(label)))


def learned_quotient_utility_bound(eta: float, n_labels: int, I: float) -> float:
    """Proposition 3 (full): I(c_hat; Y) >= I - 2 eta log|Y| - (1 + eta) h(eta / (1 + eta))."""
    return float(I - 2 * eta * np.log(n_labels) - (1 + eta) * binary_entropy(eta / (1 + eta)))
