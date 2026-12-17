"""The price-of-universality module reproduces the published values (paper, Table 3)."""
import numpy as np
import pytest

from pyquotient import price

COUNTS = {
    "Cora": [351, 217, 418, 818, 426, 298, 180],
    "CiteSeer": [264, 590, 668, 701, 596, 508],
    "PubMed": [4103, 7739, 7875],
    "MUTAG": [63, 125],
    "SST-2": [29780, 37569],
}
# values of src/results/figures.json, used for Table 3 of the paper
PAPER = {
    "Cora": dict(pi=0.9448535372266433, all=0.9972530155717012, gap=0.1009795954779531),
    "CiteSeer": dict(pi=0.9149903138659321, all=0.9981570143194766, gap=0.14904747039934804),
    "PubMed": dict(pi=0.63450859570759, all=0.9998423489437077, gap=0.3875298439695589),
    "MUTAG": dict(half=0.39995259067138933, all=0.9884373703432278, gap=0.637736085566895),
    "SST-2": dict(half=0.4014426566525401, all=0.9999700139800901, gap=0.68644457955022),
}


@pytest.mark.parametrize("row", price.collapse_table(COUNTS), ids=list(COUNTS))
def test_collapse_table_matches_paper(row):
    ref = PAPER[row["dataset"]]
    assert row["collapse_all_fraction"] == pytest.approx(ref["all"], abs=1e-12)
    assert row["min_merge_gap"] == pytest.approx(ref["gap"], abs=1e-12)
    if "pi" in ref:
        assert row["collapse_pi_fraction"] == pytest.approx(ref["pi"], abs=1e-12)
    else:
        assert row["U_pi_over_tau_at_half"] == pytest.approx(ref["half"], abs=1e-9)


def test_kappa_deterministic_and_general():
    assert price.kappa(np.eye(4)) == pytest.approx(2 * np.log(2))
    P = np.array([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5]])
    k = price.kappa(P)
    assert 0 < k < 2 * np.log(2)


def test_binary_price_strictly_between():
    w = np.array([0.4, 0.6])
    I = price.decision_information(w)
    for f in (0.1, 0.5, 0.9):
        r = price.binary_price(f * I, w[0])
        assert 0 < r["utility"] < f * I                       # Theorem 5
        assert r["masses"].sum() == pytest.approx(1.0, abs=1e-6)


def test_tolerance_bounds_ordered():
    w = np.array([0.3, 0.3, 0.4])
    b = price.tolerance_bounds(0.5 * price.decision_information(w), 0.01, w)
    assert 0 < b["lower"] <= b["upper"]


def test_merge_gap_deterministic_formula():
    w = np.array([0.2, 0.3, 0.5])
    D = price.merge_gaps(w)
    s = 0.5
    rho = 0.2 / s
    assert D[0, 1] == pytest.approx(s * (-(rho * np.log(rho) + (1 - rho) * np.log(1 - rho))))
