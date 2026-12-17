"""End-to-end audit on synthetic data, built as in the paper's pipeline."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

pytest.importorskip("torch")
from pyquotient import Audit, AuditResult, releases, witnesses  # noqa: E402
from pyquotient.cli import main  # noqa: E402


def pipeline(n=900, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 6)).astype(np.float32)
    y = ((X[:, 0] + 0.5 * X[:, 1] > 0).astype(int) + (X[:, 2] > 1)).astype(np.int64)
    perm = r.permutation(n)
    enc, att, test = perm[: n // 2], perm[n // 2: 3 * n // 4], perm[3 * n // 4:]
    plain = np.c_[X, r.normal(size=(n, 2))]
    post = LogisticRegression(max_iter=2000).fit(plain[enc], y[enc]).predict_proba(plain)
    hide = X[:, 5]
    rel = {"plain": plain}
    rel.update({k: v for k, (v, _, _) in releases.all_releases(post, enc, hide, seed=0).items()})
    targets = {"x3_q": witnesses.quantile_bins(X[:, 3]), "x4_q": witnesses.quantile_bins(X[:, 4]),
               "hide_q": witnesses.quantile_bins(hide)}
    targets.update(witnesses.witness_targets(y, hide, X, seed=0))
    return rel, y, targets, att, test


def test_audit(tmp_path):
    rel, y, targets, att, test = pipeline()
    groups = dict(embedding=["plain"], posterior=["posterior"],
                  hard_code=[k for k in rel if k.startswith("quotient_K")])
    res = Audit(rel, y, targets, att, test, attackers=("mlp_ref", "plugin", "linear"), groups=groups).run()
    assert set(res.configs()) >= {"paper", "linear", "best"}
    top = res.headline("paper")
    assert top["posterior"]["release"] == "posterior"
    assert res.price_curve() and res.delta_sweep()
    assert "linear" in res.stability()
    assert set(res.certificates) == {k for k in rel if k not in ("plain", "posterior")}
    for c in res.certificates.values():
        assert c["reid_bayes_rate"] <= c["reid_bound"] + 1e-12
    html = res.to_html(tmp_path / "a.html")
    assert "Near sufficiency" in html and "Table 3" in html
    res.to_json(tmp_path / "a.json")
    back = AuditResult.from_json(tmp_path / "a.json")
    assert back.headline("paper") == top
    assert "pyquotient audit" in res.summary()


def test_cli(tmp_path, capsys):
    rel, y, targets, att, test = pipeline(500)
    f = tmp_path / "d.npz"
    np.savez(f, y=y, plain=rel["plain"], posterior=rel["posterior"], code=rel["quotient_K3"],
             t=targets["x3_q"], att=att, test=test)
    main(["audit", str(f), "--y", "y", "--release", "plain", "--release", "posterior", "--release", "quotient_K3=code",
          "--target", "t", "--att", "att", "--test", "test", "--attackers", "mlp_ref,plugin"])
    main(["certify", str(f), "--codes", "code", "--target", "t"])
    main(["price", "--counts", "351,217,418,818,426,298,180", "--eps", "0.01"])
    out = capsys.readouterr().out
    assert "Proposition 2a" in out and "Theorem 4" in out and "pyquotient audit" in out
