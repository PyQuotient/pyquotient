"""Regenerate the figures of the documentation (docs/assets), static and interactive.

    python examples/quickstart.py      # writes examples/digits_audit.json (about two minutes)
    python docs/make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pyquotient import AuditResult, viz  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "assets")
res = AuditResult.from_json(os.path.join(HERE, "..", "examples", "digits_audit.json"))


def both(fn, name, *args, **kw):
    fn(*args, path=os.path.join(OUT, f"{name}.png"), **kw)
    fn(*args, backend="plotly", path=os.path.join(OUT, f"{name}.html"), **kw)
    plt.close("all")


viz.concept(path=os.path.join(OUT, "concept.png"))
both(viz.price_of_universality, "price", 37569 / 67349)   # SST-2 label marginal, as in Figure 1 of the paper
both(viz.leakage_utility, "leakage_utility", res)
both(viz.leakage_matrix, "leakage_matrix", res)
both(viz.headline, "headline", res)
both(viz.price_curve, "price_curve", res)
both(viz.delta_sweep, "delta_sweep", res)
both(viz.stability, "stability", res)
print("figures written to", OUT)
