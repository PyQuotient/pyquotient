"""Text and HTML renderings of an AuditResult. Every number comes from ``pyquotient.analysis``."""
from __future__ import annotations

import html as _h

import numpy as np

from . import analysis as A

__all__ = ["render_text", "render_html", "render_markdown", "render_latex"]


def _f(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def _pc(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _releases(res):
    P = res.pool("paper", True)
    nat = A.natural_targets(P)
    task = res.task_table()["rows"]
    rows = []
    for i, n in enumerate(P["names"]):
        t = task[n]
        rows.append(dict(name=n, family=P["family"][i], discrete=res.settings["discrete"][n], u=P["u"][i],
                         acc=t["acc"], ce=t["ce"], ece=t["ece"], leak=float(P["L"][i, nat].mean())))
    return rows


def render_text(res) -> str:
    s = res.settings
    L = [f"pyquotient audit: {len(s['releases'])} releases, {len(s['targets'])} targets, seeds {s['seeds']}, "
         f"attacker split {s['n_attacker']}, test split {s['n_test']}", "",
         f"{'release':<16}{'family':<10}{'u':>7}{'acc':>8}{'CE':>8}{'ECE':>8}{'leak':>8}"]
    for r in _releases(res):
        L.append(f"{r['name']:<16}{r['family']:<10}{_f(r['u']):>7}{_f(r['acc']):>8}{_f(r['ce']):>8}"
                 f"{_f(r['ece']):>8}{_f(r['leak']):>8}")
    L += ["", "u: I(Z;Y) / best in the pool (paper attacker, clipped). acc, CE, ECE: decision head of the attacker chosen",
          "on validation. leak: mean I(Z;S)/H(S) over natural targets (paper attacker, clipped).", ""]
    for c in [c for c in ("paper", "best") if c in res.configs()]:
        for k, v in res.headline(c, clip=False).items():
            L.append(f"{v['release']} vs {s['embedding']} ({c} attacker, raw): not more on {_pc(v['frac_le_0'])} of targets, "
                     f"{_pc(v['frac_le_001'])} within 0.01, max excess {_f(v['max_excess'])}, mean leak (all targets) "
                     f"{_f(v['mean_leak_plain'])} -> {_f(v['mean_leak'])}, utility kept {_f(v['u_kept'])}")
    curve = {round(r["tau"], 2): r for r in res.price_curve()}
    if 0.7 in curve:
        r = curve[0.7]
        sw = {x["delta"]: x["u_star_over_tau"] for x in res.delta_sweep()}
        L += ["", f"tau = 0.7 (all targets, as in Table 2): {r['n_feasible']} feasible releases, {r['n_winners']} least-leaking on some target, "
                  f"price {_f(r['price'])}; best single release within 0.01 keeps {_f(sw.get(0.01))} of tau"]
    st = res.stability()
    if st:
        L += ["", "ordering against the paper attacker (pairs separated by > 0.01):"]
        for c, v in st.items():
            L.append(f"  {c:<10} agree {_pc(v['agree'])}  tie {_pc(v['tie'])}  reverse {100 * v['reverse']:.1f}%  (n = {v['n']})")
    if res.certificates:
        L += ["", "certificates of the discrete releases on the test split (Proposition 2):"]
        for k, c in res.certificates.items():
            L.append(f"  {k:<16} cells {c['cells']:>4}  re-identification <= {_f(c['reid_bound'], 4)}  "
                     f"(exact Bayes rate {_f(c['reid_bayes_rate'], 4)})")
    th = res.theory
    if th:
        L += ["", f"theory for this label marginal (Table 3, deterministic labels): m = {th['m']}, "
                  f"U* = 0 for tau/I <= {_f(th['collapse_all_fraction'], 6)} against all encoders"]
        if th["collapse_pi_fraction"] is not None:
            L.append(f"  against codes of the quotient: U*_pi = 0 for tau/I < {_f(th['collapse_pi_fraction'])}")
        else:
            L.append(f"  against codes of the quotient: U*_pi / tau = {_f(th['U_pi_over_tau_at_half'])} at tau = I/2")
    return "\n".join(L)


_CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:2rem auto;max-width:1100px;color:#1b1b1b;line-height:1.45}
h1{font-size:1.5rem;margin-bottom:.2rem}h2{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid #ddd;padding-bottom:.2rem}
table{border-collapse:collapse;font-size:.85rem;margin:.6rem 0}th,td{padding:.25rem .55rem;border:1px solid #e3e3e3;text-align:right}
th{background:#f6f6f4;text-align:center}td.l{text-align:left}.muted{color:#666;font-size:.85rem}
"""


def _table(head, rows):
    out = ["<table><tr>" + "".join(f"<th>{_h.escape(h)}</th>" for h in head) + "</tr>"]
    for r in rows:
        out.append("<tr>" + "".join(f"<td class='l'>{_h.escape(str(c))}</td>" if i == 0 else f"<td>{_h.escape(str(c))}</td>"
                                    for i, c in enumerate(r)) + "</tr>")
    return "".join(out) + "</table>"


def render_html(res) -> str:
    s = res.settings
    e = _h.escape
    out = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>pyquotient audit</title>"
           f"<style>{_CSS}</style></head><body><h1>Release audit</h1>",
           f"<p class='muted'>pyquotient {e(s['version'])}. {len(s['releases'])} releases, {len(s['targets'])} targets, "
           f"seeds {e(str(s['seeds']))}, attacker split {s['n_attacker']} records (85% training, 15% validation), "
           f"test split {s['n_test']} records. Estimates in nats: I(Z;S) = H(S) &minus; CE of a trained attacker on the test "
           f"split, a lower bound reached by that attacker (Appendix F).</p>"]

    out.append("<h2>Releases</h2>")
    out.append(_table(["release", "family", "discrete", "u = I(Z;Y)/max", "accuracy", "log-loss", "ECE", "mean leakage"],
                      [[r["name"], r["family"], "yes" if r["discrete"] else "no", _f(r["u"]), _f(r["acc"]), _f(r["ce"]),
                        _f(r["ece"]), _f(r["leak"])] for r in _releases(res)]))
    out.append("<p class='muted'>u and mean leakage (I(Z;S)/H(S) over the natural targets) use the paper's attacker with "
               "estimates clipped at 0, as in Section 5. Accuracy, log-loss and ECE (15 bins) are those of the decision head "
               "of the attacker chosen on validation, as in Tables 6 and 10.</p>")

    out.append(f"<h2>Near sufficiency: posterior and finest hard code against '{e(s['embedding'])}'</h2>")
    rows = []
    for c in [c for c in ("paper", "best") if c in res.configs()]:
        for v in res.headline(c, clip=False).values():
            rows.append([v["release"], c, _pc(v["frac_le_0"]), _pc(v["frac_le_001"]), _f(v["max_excess"]),
                         _f(v["mean_leak_plain"]), _f(v["mean_leak"]), _f(v["u_kept"])])
    out.append(_table(["release", "attacker", "targets not more (no tolerance)", "within 0.01", "largest excess",
                       "mean leakage of the embedding (all targets)", "mean leakage (all targets)", "utility kept"], rows))
    out.append("<p class='muted'>Raw estimates, all targets, as in Table 4. When the posterior and the hard codes are "
               "computed from the embedding, their true leakage cannot exceed the embedding's on any target "
               "(post-processing); an excess then measures the attacker, not the release (Appendix I). 'best' is the "
               "attacker with the lowest validation cross-entropy per release and target.</p>")

    out.append("<h2>Below sufficiency</h2>")
    curve = res.price_curve()
    out.append(_table(["tau", "feasible releases", "price", "least leaking on some target", "best release"],
                      [[_f(r["tau"], 2), r["n_feasible"], _f(r["price"]), r["n_winners"], r["best"]] for r in curve]))
    sw = res.delta_sweep()
    out.append(_table(["tolerance delta at tau = 0.7"] + [_f(x["delta"], 3) for x in sw],
                      [["share of tau kept by the best single release"] + [_f(x["u_star_over_tau"], 2) for x in sw]]))
    out.append("<p class='muted'>Feasible: u &ge; tau. Price: smallest, over feasible releases, of the largest excess over "
               "the per-target minimum (0 iff one release wins every target). All targets (natural and witnesses), as in "
               "Table 2; paper attacker, clipped estimates. The tolerance sweep uses all targets too. Levels with no "
               "feasible release are omitted.</p>")

    st = res.stability()
    out.append("<h2>Does the ordering depend on the attacker?</h2>")
    if st:
        out.append(_table(["attacker", "agree", "tie (within 0.01)", "reverse", "pairs"],
                          [[c, _pc(v["agree"]), _pc(v["tie"]), f"{100 * v['reverse']:.1f}%", v["n"]] for c, v in st.items()]))
        out.append("<p class='muted'>Pairs of releases and targets that the paper attacker separates by more than 0.01, "
                   "raw estimates (Table 5). For discrete codes every configuration other than 'paper' and 'best' uses "
                   "the contingency table.</p>")
    else:
        out.append("<p class='muted'>Only one attacker configuration was run (attackers = mlp_ref): nothing to compare.</p>")

    tt = res.task_table()
    if s.get("groups"):
        out.append("<h2>At matched task performance</h2>")
        for crit, title in (("acc", "accuracy (Table 6)"), ("ce", "log-loss (Table 10)")):
            out.append(f"<p>Closest to the embedding in {title}</p>")
            out.append(_table(["group", "release", "accuracy", "log-loss", "ECE", "mean leakage"],
                              [[g, v["release"], _f(v["acc"]), _f(v["ce"]), _f(v["ece"]), _f(v["mean_leak_nat"])]
                               for g, v in tt["matched"][crit].items()]))
        out.append("<p class='muted'>Mean leakage on natural targets with the attacker chosen on validation, raw.</p>")

    if res.certificates:
        out.append("<h2>Certificates of the discrete releases (Proposition 2)</h2>")
        out.append(_table(["release", "cells |c|", "re-identification bound |c|/n", "exact Bayes rate"],
                          [[k, c["cells"], _f(c["reid_bound"], 4), _f(c["reid_bayes_rate"], 4)]
                           for k, c in res.certificates.items()]))
        out.append("<p class='muted'>On the test split as gallery (n records). Both hold for every attacker who knows the "
                   "release mechanism; continuous releases have no such certificate and are not listed.</p>")

    th = res.theory
    if th:
        out.append("<h2>The price of universality for this label marginal (Table 3)</h2><ul>")
        out.append(f"<li>Against all encoders: U* = 0 for tau/I &le; {_f(th['collapse_all_fraction'], 6)} (Theorem 2).</li>")
        if th["collapse_pi_fraction"] is not None:
            out.append(f"<li>Against codes of the quotient: U*<sub>&pi;</sub> = 0 for tau/I &lt; "
                       f"{_f(th['collapse_pi_fraction'])} (Theorem 4).</li>")
        else:
            out.append(f"<li>Against codes of the quotient: U*<sub>&pi;</sub>/tau = {_f(th['U_pi_over_tau_at_half'])} at "
                       f"tau = I/2 (Theorem 5).</li>")
        out.append(f"</ul><p class='muted'>Class counts of all {th['n']} records, deterministic labels, equally likely "
                   f"records, as in Table 3.</p>")
    out.append("</body></html>")
    return "\n".join(out)


# ----------------------------------------------------------------------- Markdown and LaTeX
def render_markdown(res, config="paper") -> str:
    """Releases table and headline as Markdown, formulas in ``$...$`` (GitHub, Jupyter, MkDocs)."""
    s = res.settings
    L = [f"### pyquotient audit: {len(s['releases'])} releases, {len(s['targets'])} targets", "",
         "| release | family | $u$ | accuracy | CE | ECE | leakage |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in _releases(res):
        L.append(f"| {r['name']} | {r['family']} | {_f(r['u'])} | {_f(r['acc'])} | {_f(r['ce'])} | "
                 f"{_f(r['ece'])} | {_f(r['leak'])} |")
    L += ["", "$u = I(Z;Y)/\\max_{Z'} I(Z';Y)$ (paper attacker, clipped); leakage: mean of "
          "$I(Z;S)/H(S)$ over the natural targets $S$.", ""]
    for k, v in res.headline(config, clip=False).items():
        L.append(f"- **{v['release']}** vs {s['embedding']}: not more leaking on {_pc(v['frac_le_0'])} of the "
                 f"targets ({_pc(v['frac_le_001'])} within $0.01$), largest excess {_f(v['max_excess'])}, "
                 f"utility kept {_f(v['u_kept'])}.")
    return "\n".join(L) + "\n"


def render_latex(res, label=None) -> str:
    """Releases table as LaTeX (booktabs), ready to ``\\input`` in a paper."""
    esc = lambda x: str(x).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    L = [r"\begin{table}[t]\centering\small", r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r"release & family & $u$ & acc. & CE & ECE & leakage \\", r"\midrule"]
    for r in _releases(res):
        L.append(" & ".join([esc(r["name"]), esc(r["family"]), _f(r["u"]), _f(r["acc"]), _f(r["ce"]),
                             _f(r["ece"]), _f(r["leak"])]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Releases audited with pyquotient. $u = I(Z;Y)/\max_{Z'}I(Z';Y)$; accuracy, "
          r"cross-entropy (CE) and expected calibration error (ECE) of the decision head; leakage: "
          r"mean of $I(Z;S)/H(S)$ over the natural targets $S$ (paper attacker).}"]
    if label:
        L.append(r"\label{" + label + "}")
    L.append(r"\end{table}")
    return "\n".join(L) + "\n"
