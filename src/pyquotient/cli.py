"""Command line: ``pyquotient {audit,certify,price}``.

Data come from one ``.npz`` file, one row per record, e.g.
``np.savez("d.npz", y=y, plain=emb, posterior=p1, quotient_K4=codes, age_q=age_q, att=att_idx, test=test_idx)``.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import __version__


def _pairs(items):
    out = {}
    for it in items or []:
        name, _, key = it.partition("=")
        out[name] = key or name
    return out


def _load(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def cmd_audit(a):
    from .audit import Audit
    D = _load(a.data)
    rel = {n: D[k] for n, k in _pairs(a.release).items()}
    tg = {n: D[k] for n, k in _pairs(a.target).items()}
    res = Audit(rel, D[a.y], tg, D[a.att], D[a.test], embedding=a.embedding, posterior=a.posterior,
                attackers=tuple(a.attackers.split(",")) if a.attackers else None,
                seeds=tuple(int(s) for s in a.seeds.split(","))).run(verbose=a.verbose)
    print(res.summary())
    if a.html:
        res.to_html(a.html)
        print(f"\nHTML: {a.html}")
    if a.json:
        res.to_json(a.json)
        print(f"JSON: {a.json}")


def cmd_certify(a):
    from .certificates import cell_certificate, cells, maximal_leakage, reid_bayes_rate, reid_bound
    D = _load(a.data)
    c = D[a.codes]
    out = dict(cells=cells(c), maximal_leakage=maximal_leakage(c), reid_bound=reid_bound(c),
               reid_bayes_rate=reid_bayes_rate(c),
               success_bound={n: cell_certificate(c, D[k]) for n, k in _pairs(a.target).items()})
    print(f"cells |c| = {out['cells']}, maximal leakage log|c| = {out['maximal_leakage']:.4f} nats (Proposition 2c)")
    print(f"re-identification <= |c|/n = {out['reid_bound']:.4f}; exact Bayes rate {out['reid_bayes_rate']:.4f}")
    for n, b in out["success_bound"].items():
        print(f"  {n}: any attacker succeeds with probability <= {b:.4f} (Proposition 2a)")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


def cmd_price(a):
    from .price import collapse_table, tolerance_bounds
    counts = [float(x) for x in a.counts.split(",")]
    r = collapse_table({"task": counts})[0]
    print(f"m = {r['m']}, n = {r['n']}, I = H(Y) = {r['I']:.4f} nats, min merge gap {r['min_merge_gap']:.4f}")
    print(f"all encoders: U* = 0 for tau/I <= {r['collapse_all_fraction']:.6f} (Theorem 2)")
    if r["collapse_pi_fraction"] is not None:
        print(f"codes of the quotient: U*_pi = 0 for tau/I < {r['collapse_pi_fraction']:.4f} (Theorem 4)")
    else:
        print(f"codes of the quotient: U*_pi / tau = {r['U_pi_over_tau_at_half']:.4f} at tau = I/2 (Theorem 5)")
    if a.eps is not None:
        b = tolerance_bounds(a.tau_fraction * r["I"], a.eps, np.array(counts) / sum(counts))
        print(f"eps = {a.eps}, tau = {a.tau_fraction} I: U*_eps >= {b['lower']:.4f}; "
              f"<= {b['upper']:.4f} if inputs are continuous within classes (Theorem 3)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="pyquotient", description="Methods of 'Universal Privacy Is All-or-Nothing'.")
    p.add_argument("--version", action="version", version=f"pyquotient {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("audit", help="attack releases with the paper's attackers and run its analyses")
    q.add_argument("data")
    q.add_argument("--y", required=True, help="key of the decision labels")
    q.add_argument("--release", action="append", required=True, metavar="NAME[=KEY]",
                   help="integer 1-D arrays are discrete codes, other arrays continuous releases")
    q.add_argument("--target", action="append", required=True, metavar="NAME[=KEY]")
    q.add_argument("--att", required=True, help="key of the attacker-split indices")
    q.add_argument("--test", required=True, help="key of the test-split indices")
    q.add_argument("--embedding", default="plain")
    q.add_argument("--posterior", default="posterior")
    q.add_argument("--attackers", help="comma list among mlp_ref,linear,mlp_indep,knn,gbdt,plugin (default: all)")
    q.add_argument("--seeds", default="0")
    q.add_argument("--html")
    q.add_argument("--json")
    q.add_argument("-v", "--verbose", action="store_true")
    q.set_defaults(fn=cmd_audit)

    c = sub.add_parser("certify", help="Proposition 2 certificates of a deterministic code")
    c.add_argument("data")
    c.add_argument("--codes", required=True)
    c.add_argument("--target", action="append", metavar="NAME[=KEY]")
    c.add_argument("--json")
    c.set_defaults(fn=cmd_certify)

    r = sub.add_parser("price", help="price of universality for class counts (Table 3, Theorem 3)")
    r.add_argument("--counts", required=True, help="e.g. 351,217,418,818,426,298,180")
    r.add_argument("--eps", type=float)
    r.add_argument("--tau-fraction", type=float, default=0.5)
    r.set_defaults(fn=cmd_price)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
