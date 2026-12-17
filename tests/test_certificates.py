"""Propositions 2 and 3 on random populations (each record equally likely), checked exactly."""
import numpy as np
import pytest

from pyquotient import certificates as C
from pyquotient.info import guess_probability

rng = np.random.default_rng(1)


def joint(a, b):
    t = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(t, (a, b), 1.0)
    return t / t.sum()


@pytest.mark.parametrize("trial", range(40))
def test_proposition_2a(trial):
    n = int(rng.integers(20, 300))
    c = rng.integers(0, int(rng.integers(1, 12)), n)
    for s in (rng.integers(0, int(rng.integers(2, 6)), n), c % 3, np.arange(n)):
        assert guess_probability(joint(s, c)) <= C.cell_certificate(c, s) + 1e-12
    # re-identification of equally likely records: the Bayes rate equals cells/n
    assert guess_probability(joint(np.arange(n), c)) == pytest.approx(C.reid_bayes_rate(c))
    assert C.reid_bayes_rate(c) <= C.reid_bound(c) + 1e-12


def test_maximal_leakage():
    assert C.maximal_leakage(np.array([0, 1, 2, 2])) == pytest.approx(np.log(3))


def test_proposition_3():
    y = np.array([0, 1, 1, 0, 2])
    assert C.learned_quotient_eta(np.array([0, 1, 0, 0, 2]), y) == pytest.approx(0.2)
    I = np.log(3)
    assert C.learned_quotient_utility_bound(0.0, 3, I) == pytest.approx(I)
    assert C.learned_quotient_utility_bound(0.1, 3, I) < I
