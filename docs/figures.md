# Figures and exports

`pyquotient.viz` draws what pyquotient computes, nothing else. Every function returns the figure
and saves it when given `path`:

- `backend="matplotlib"` (the default) gives a PNG, SVG or PDF;
- `backend="plotly"` gives an interactive HTML page where hovering a point or a cell shows the
  release, the target and the value;
- `theme="dark"` switches to the dark palette.

```bash
pip install "pyquotient[viz]"      # matplotlib and plotly
```

The figures below come from the audit of `examples/quickstart.py` (scikit-learn digits) and are
produced by `docs/make_figures.py`. The links under each one open its interactive version.

## Releases

```python
from pyquotient import viz
viz.leakage_utility(result, path="leakage_utility.png")
viz.leakage_utility(result, backend="plotly", path="leakage_utility.html")
viz.leakage_matrix(result)
```

![Utility against leakage](assets/leakage_utility.png)

*Utility $u$ against the mean of $I(Z;S)/H(S)$ over the natural targets, one panel per family of
releases (the others in grey).*
[interactive](assets/leakage_utility.html){ target=_blank }

![Leakage of every release on every target](assets/leakage_matrix.png)

*Releases sorted by utility; the witnesses are drawn after the vertical line.*
[interactive](assets/leakage_matrix.html){ target=_blank }

## The headline comparison

```python
viz.headline(result)        # embedding, posterior and finest hard code, per target (Table 4)
viz.stability(result)       # do the other attackers order the releases as the paper's?
```

![Headline](assets/headline.png)

[interactive](assets/headline.html){ target=_blank }

![Stability across attackers](assets/stability.png)

[interactive](assets/stability.html){ target=_blank }

## Price of universality

```python
viz.price_curve(result)                 # measured: price, least-leaking releases, U*(tau)
viz.delta_sweep(result, tau=0.7)        # tolerating a little leakage
viz.price_of_universality(w0=0.5)       # exact, binary decision (Theorem 5)
```

![Measured price](assets/price_curve.png)

[interactive](assets/price_curve.html){ target=_blank }

![Tolerating leakage](assets/delta_sweep.png){ width="560" }

[interactive](assets/delta_sweep.html){ target=_blank }

![Exact price, binary decision](assets/price.png){ width="520" }

*Class mass $w = 37569/67349$, the label marginal of SST-2 used in Figure 1 of the paper.*
[interactive](assets/price.html){ target=_blank }

## Tables

```python
result.to_markdown("audit.md")               # releases table and headline
result.to_latex("audit.tex", label="tab:q")
```
