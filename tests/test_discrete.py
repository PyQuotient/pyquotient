"""Exact Blackwell machinery on finite tasks (Proposition 1, Theorem 1)."""
import numpy as np
import pytest

from pyquotient import DiscreteTask, deficiency

rng = np.random.default_rng(0)


def task():
    # 6 inputs, 3 decision classes, two inputs per class, stochastic labels
    post = np.array([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]])
    cls = np.array([0, 0, 1, 1, 2, 2])
    return DiscreteTask(rng.dirichlet(np.ones(6) * 3), post[cls])


def test_quotient_found():
    t = task()
    assert t.m == 3
    assert t.I > 0
    assert t.is_sufficient(t.quotient_channel())


def test_quotient_is_garbling_of_every_sufficient_release():
    t = task()
    identity = np.eye(t.n)                                    # reveals the input: sufficient
    assert t.compare(t.quotient_channel(), identity) == "A safer"
    assert t.universally_safe_among(t.quotient_channel(), [identity, t.quotient_channel()])


def test_erasure_utility_and_order():
    t = task()
    E = t.erasure_channel(0.4)
    assert t.utility(E) == pytest.approx(0.4 * t.I, rel=1e-9)
    assert t.compare(E, t.quotient_channel()) == "A safer"


def test_phase_transition_witnesses_incomparable():
    """Theorem 1b: E and N of equal utility are incomparable (neither simulates the other)."""
    t = task()
    tau = 0.5 * t.I
    E, N = t.erasure_channel(tau / t.I), t.noisy_channel_for_utility(tau)
    assert t.utility(N) == pytest.approx(tau, rel=1e-6)
    assert t.compare(E, N) == "incomparable"


def test_guess_bound_by_deficiency():
    """Lemma op: P_success(S|Z) <= P_success(S|source) + deficiency(source -> Z)."""
    t = task()
    for _ in range(30):
        Z = rng.dirichlet(np.ones(4), size=t.n)
        S = rng.dirichlet(np.ones(3), size=t.n)
        Q = t.quotient_channel()
        d = t.deficiency(Q, Z)
        assert t.guess(Z, S) <= t.guess(Q, S) + d + 1e-9
