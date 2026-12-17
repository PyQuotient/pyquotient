"""Parity with the paper's code: the ported attackers and release constructions, run on the
same synthetic data, must return exactly what the supplementary scripts return. Skipped when
the paper's code or PyTorch is not available (set PYQUOTIENT_PAPER_CODE to the folder that
holds run_attacker_robustness.py)."""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.environ.get("PYQUOTIENT_PAPER_CODE",
                      os.path.join(HERE, "..", "..", "Rebuttal ICLR 2027", "supplementary", "code"))
pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.join(CODE, "run_attacker_robustness.py")),
                                reason="the paper's code is not available")


@pytest.fixture(scope="module")
def paper():
    sys.path[:0] = [CODE]
    import run_attacker_robustness as RA
    import run_real_xps as RX
    return RA, RX


def data(n=700, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 5)).astype(np.float32)
    y = (X[:, 0] + 0.3 * r.normal(size=n) > 0).astype(np.int64) + (X[:, 1] > 0.8)
    targets = {"t_a": (X[:, 2] > 0).astype(np.int64), "t_b": np.searchsorted([-0.5, 0.5], X[:, 3]).astype(np.int64)}
    perm = r.permutation(n)
    D = dict(y=y, targets=targets, enc=perm[: n // 3], att=perm[n // 3: 2 * n // 3], test=perm[2 * n // 3:],
             hide_score=X[:, 4].astype(np.float64), named="t_a")
    return X, D


def same(a, b):
    for k in ("CE_val", "CE", "acc", "ece"):
        np.testing.assert_allclose(np.array(a[k], float), np.array(b[k], float), rtol=0, atol=1e-6, err_msg=k)


@pytest.mark.parametrize("discrete", [False, True])
def test_attackers_identical(paper, discrete):
    RA, _ = paper
    from pyquotient.attackers import attack
    X, D = data()
    R = (X[:, 0] > 0).astype(np.int64) * 3 + np.searchsorted([-1, 0, 1], X[:, 1]) if discrete else X[:, :4]
    labels = [D["y"]] + list(D["targets"].values())
    mine = attack(R, labels, D["att"], D["test"], seed=1, discrete=discrete)
    P = RA.prepare(D, R, 1, discrete)
    ref = {"mlp_ref": RA.mlp_ref(P, 1)}
    if discrete:
        ref["plugin"] = RA.plugin(P, R)
    else:
        ref.update(linear=RA.linear_probe(P, 1), mlp_indep=RA.mlp_indep(P, 1), knn=RA.knn(P), gbdt=RA.gbdt(P, 1))
    assert set(mine["attackers"]) == set(ref)
    np.testing.assert_allclose(mine["H"], P.H, atol=1e-12)
    for f in ref:
        same(mine["attackers"][f], ref[f])


def test_releases_identical(paper):
    _, RX = paper
    from pyquotient.releases import derived_codes, quotient_codes
    X, D = data()
    r = np.random.default_rng(3)
    for m in (2, 3):
        logits = X[:, :m] + r.normal(size=(len(X), m))
        post = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        a, base_a = quotient_codes(post, D["enc"], seed=2)
        b, base_b = RX.quotient_codes(D, post, 2)
        assert a.keys() == b.keys()
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
        da = derived_codes(base_a, post, D["hide_score"], seed=2, named_target=D["targets"][D["named"]])
        db = RX.derived_codes(D, base_b, post, 2)
        assert da.keys() == db.keys()
        for k in da:
            np.testing.assert_array_equal(da[k], db[k])


def test_witnesses_identical(paper, monkeypatch):
    """The witness targets are built inside run_real_xps.run: run it on synthetic data and stop
    it right after the witnesses are built."""
    _, RX = paper
    from pyquotient.witnesses import witness_targets
    X, D = data()
    D = dict(D, kind="tabular", X=torch.tensor(X), targets=dict(D["targets"]))
    captured = {}

    class Stop(Exception):
        pass

    def stop(Dx, *a, **k):
        captured.update(Dx["targets"])
        raise Stop

    monkeypatch.setitem(RX.LOADERS, "synthetic", lambda s: D)
    monkeypatch.setattr(RX, "train_encoder", stop)
    with pytest.raises(Stop):
        RX.run("synthetic", 4)
    mine = witness_targets(D["y"], D["hide_score"], X, seed=4)
    for k, v in mine.items():
        np.testing.assert_array_equal(v, captured[k])
