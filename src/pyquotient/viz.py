"""Figures of pyquotient, static (matplotlib) or interactive (plotly).

Every chart draws quantities that pyquotient computes, nothing else:

    leakage_utility(result)       utility against mean leakage, one panel per family of releases
    leakage_matrix(result)        leakage of every release on every target (witnesses apart)
    headline(result)              per target: embedding, posterior and finest hard code (Table 4)
    price_curve(result)           price, number of least-leaking releases and U* against tau
    delta_sweep(result)           share of tau kept by one release as the tolerance grows
    stability(result)             orderings of the other attackers against the paper's
    price_of_universality(w0)     exact U*_pi(tau) of a binary decision (Theorem 5, Figure 1)
    concept()                     the phase transition in one picture (matplotlib only)

All take ``backend="matplotlib"`` (default) or ``"plotly"``, ``theme="light"`` or ``"dark"`` and
``path``; they return the figure.  Formulas are typeset by LaTeX when a TeX installation is
found (``use_tex(False)`` turns it off), by matplotlib's mathtext otherwise, and by MathJax in
the interactive pages.
Install the extras with ``pip install "pyquotient[viz]"``.
"""
from __future__ import annotations

import numpy as np

from . import _style as S
from .analysis import natural_targets

__all__ = ["leakage_utility", "leakage_matrix", "headline", "price_curve", "delta_sweep",
           "stability", "price_of_universality", "concept", "use_tex"]

use_tex = S.use_tex


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _pct(v, nd=0):
    return "n/a" if v is None or not np.isfinite(v) else f"{100 * v:.{nd}f}%"


_HOVER = ["price", "least-leaking releases", "U*(τ)"]     # hover labels (no MathJax there)


# ------------------------------------------------------------------------ leakage vs utility
def leakage_utility(result, config="paper", backend="matplotlib", theme="light", path=None):
    """Utility u = I(Z;Y) / best in the pool against the mean leakage I(Z;S)/H(S) over the
    natural targets, one panel per family of releases (the others in grey behind)."""
    S.check_backend(backend)
    t = S.theme(theme)
    P = result.pool(config, True)
    nat = natural_targets(P)
    leak = P["L"][:, nat].mean(1)
    fams = sorted(set(P["family"]), key=lambda f: (f != "embed", f))
    cols = 3
    rows_ = int(np.ceil(len(fams) / cols))
    title = f"Utility and mean leakage of every release ({config} attacker)"
    if backend == "plotly":
        from plotly.subplots import make_subplots
        fig = make_subplots(rows=rows_, cols=cols, subplot_titles=fams, shared_xaxes=True,
                            shared_yaxes=True, horizontal_spacing=0.04, vertical_spacing=0.12)
        for k, f in enumerate(fams):
            r, c = k // cols + 1, k % cols + 1
            fig.add_scatter(x=P["u"], y=leak, mode="markers", showlegend=False, hoverinfo="skip",
                            marker=dict(size=8, color=t["grid"]), row=r, col=c)
            idx = [i for i, g in enumerate(P["family"]) if g == f]
            idx.sort(key=lambda i: P["u"][i])
            fig.add_scatter(x=P["u"][idx], y=leak[idx], mode="lines+markers", showlegend=False,
                            text=[P["names"][i] for i in idx],
                            line=dict(color=t["series"][0], width=2),
                            marker=dict(size=11, color=t["series"][0], line=dict(width=2, color=t["surface"])),
                            hovertemplate="<b>%{text}</b><br>utility %{x:.3f}<br>mean leakage %{y:.3f}<extra></extra>",
                            row=r, col=c)
        fig.update_layout(**S.plotly_layout(t, title, height=260 * rows_ + 120))
        fig.update_xaxes(title=r"utility $u$", range=[-0.03, 1.05])
        fig.update_yaxes(title=r"mean leakage $I(Z;S)/H(S)$")
        return S.finish(fig, path)
    plt = _plt()
    with S.mpl(theme) as t:
        fig, axs = plt.subplots(rows_, cols, figsize=(15, 4.3 * rows_ + 0.8), sharex=True, sharey=True,
                                squeeze=False)
        for k, ax in enumerate(axs.flat):
            if k >= len(fams):
                ax.axis("off")
                continue
            f = fams[k]
            ax.scatter(P["u"], leak, s=40, color=t["grid"], zorder=1)
            idx = sorted((i for i, g in enumerate(P["family"]) if g == f), key=lambda i: P["u"][i])
            ax.plot(P["u"][idx], leak[idx], color=t["series"][0], lw=2, zorder=2)
            ax.scatter(P["u"][idx], leak[idx], s=80, color=t["series"][0], edgecolor=t["surface"],
                       lw=1.5, zorder=3)
            lab = [idx[-1]] + ([idx[0]] if len(idx) > 1 and P["u"][idx[-1]] - P["u"][idx[0]] > 0.15 else [])
            for i, off in zip(lab, ((-8, 10), (8, -16))):
                ax.annotate(P["names"][i], (P["u"][i], leak[i]), textcoords="offset points", xytext=off,
                            ha="right" if off[0] < 0 else "left", fontsize=S.SIZE["small"] - 1, color=t["ink"])
            ax.set_title(f, fontsize=S.SIZE["base"] + 1)
            ax.grid()
            ax.set_axisbelow(True)
            if k % cols == 0:
                ax.set_ylabel(r"mean leakage $I(Z;S)/H(S)$")
            if k // cols == rows_ - 1:
                ax.set_xlabel(r"utility $u = I(Z;Y)/\max_{Z'} I(Z';Y)$")
        fig.suptitle(title, x=0.01, ha="left", weight="semibold")
        S.layout(fig)
        return S.finish(fig, path)


# --------------------------------------------------------------------------- leakage matrix
def leakage_matrix(result, config="paper", backend="matplotlib", theme="light", path=None):
    """Leakage I(Z;S)/H(S) of every release (rows, by utility) on every target (columns;
    witnesses after the natural targets)."""
    S.check_backend(backend)
    t = S.theme(theme)
    P = result.pool(config, True)
    order = np.argsort(-P["u"])
    nat = natural_targets(P)
    wit = [i for i in range(len(P["targets"])) if i not in nat]
    cols = nat + wit
    L = P["L"][order][:, cols]
    names = [f"{P['names'][i]}  (u = {P['u'][i]:.2f})" for i in order]
    tg = [P["targets"][j] for j in cols]
    vmax = max(float(np.nanmax(L)), 1e-9)
    title = f"Leakage of every release on every target ({config} attacker)"
    if backend == "plotly":
        import plotly.graph_objects as go
        fig = go.Figure(go.Heatmap(z=L, x=tg, y=names, colorscale=S.plotly_seq(t), zmin=0, zmax=vmax,
                                   text=np.round(L, 2), texttemplate="%{text:.2f}", xgap=2, ygap=2,
                                   colorbar=dict(title="leakage"),
                                   hovertemplate="<b>%{y}</b><br>target %{x}<br>leakage %{z:.3f}<extra></extra>"))
        if wit:
            fig.add_vline(x=len(nat) - 0.5, line=dict(color=t["ink2"], width=2))
        fig.update_layout(**S.plotly_layout(t, title, height=140 + 30 * len(names)))
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        fig.update_xaxes(side="top", gridcolor="rgba(0,0,0,0)")
        return S.finish(fig, path)
    plt = _plt()
    with S.mpl(theme) as t:
        fig, ax = plt.subplots(figsize=(3.5 + 1.15 * len(tg), 1.8 + 0.44 * len(names)))
        cmap = S.seq_cmap(t)
        im = ax.imshow(L, aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
        for i in range(L.shape[0]):
            for j in range(L.shape[1]):
                fill = cmap(L[i, j] / vmax)
                hexc = "#%02x%02x%02x" % tuple(int(255 * c) for c in fill[:3])
                ax.text(j, i, f"{L[i, j]:.2f}", ha="center", va="center", color=S.ink_on(hexc),
                        fontsize=S.SIZE["small"] - 1)
        for x in np.arange(-0.5, len(tg)):
            ax.axvline(x, color=t["surface"], lw=2)
        for y in np.arange(-0.5, len(names)):
            ax.axhline(y, color=t["surface"], lw=2)
        if wit:
            ax.axvline(len(nat) - 0.5, color=t["ink2"], lw=2)
        ax.set_xticks(range(len(tg)))
        ax.set_xticklabels(tg, rotation=35, ha="left")
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cb.outline.set_visible(False)
        cb.set_label(r"leakage $I(Z;S)/H(S)$")
        ax.set_title(title, pad=16)
        S.layout(fig)
        return S.finish(fig, path)


# ---------------------------------------------------------------------------------- headline
def headline(result, config="paper", embedding=None, backend="matplotlib", theme="light", path=None):
    """Per target, the leakage of the embedding, of the posterior and of the finest hard code
    (the comparison of Table 4): a dot per release, joined per target."""
    S.check_backend(backend)
    t = S.theme(theme)
    P = result.pool(config, True)
    emb = embedding or result.settings.get("embedding", "plain")
    hl = result.headline(config, clip=True)
    rel = [(emb, "embedding")] + [(v["release"], k.replace("_", " ")) for k, v in hl.items()]
    tg = P["targets"]
    vals = {n: P["L"][P["names"].index(n)] for n, _ in rel}
    title = f"Per target: does {rel[1][0]} leak less than {emb}? ({config} attacker)"
    if backend == "plotly":
        import plotly.graph_objects as go
        fig = go.Figure()
        for k in range(len(tg)):
            v = [vals[n][k] for n, _ in rel]
            fig.add_scatter(x=[min(v), max(v)], y=[tg[k]] * 2, mode="lines", showlegend=False,
                            line=dict(color=t["grid"], width=6), hoverinfo="skip")
        for (n, lab), c in zip(rel, t["series"]):
            fig.add_scatter(x=vals[n], y=tg, mode="markers", name=f"{lab}: {n}",
                            marker=dict(size=13, color=c, line=dict(width=2, color=t["surface"])),
                            hovertemplate=f"<b>{n}</b><br>%{{y}}: %{{x:.3f}}<extra></extra>")
        fig.update_layout(**S.plotly_layout(t, title, height=160 + 34 * len(tg)))
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        fig.update_xaxes(title=r"leakage $I(Z;S)/H(S)$")
        return S.finish(fig, path)
    plt = _plt()
    with S.mpl(theme) as t:
        fig, ax = plt.subplots(figsize=(11, 1.8 + 0.5 * len(tg)))
        y = np.arange(len(tg))[::-1]
        for k in range(len(tg)):
            v = [vals[n][k] for n, _ in rel]
            ax.plot([min(v), max(v)], [y[k]] * 2, color=t["grid"], lw=6, solid_capstyle="round", zorder=1)
        for (n, lab), c, m in zip(rel, t["series"], ("o", "D", "s")):
            ax.scatter(vals[n], y, s=110, marker=m, color=c, edgecolor=t["surface"], lw=1.5, zorder=3,
                       label=f"{lab}: {n}")
        ax.set_yticks(y)
        ax.set_yticklabels(tg)
        ax.set_xlabel(r"leakage $I(Z;S)/H(S)$")
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3)
        ax.set_title(title, pad=34)
        S.layout(fig)
        return S.finish(fig, path)


# ------------------------------------------------------------------------------- price curve
def price_curve(result, config="paper", backend="matplotlib", theme="light", path=None):
    """Below sufficiency, against the utility level tau: the price (smallest largest excess
    leakage of a single release over the per-target best), the number of releases that are
    least leaking on some target, and the empirical U* (three panels sharing tau)."""
    S.check_backend(backend)
    t = S.theme(theme)
    rows = result.price_curve(config)
    tau = [r["tau"] for r in rows]
    panels = [("price", [r["price"] for r in rows], "price (excess leakage)"),
              ("n_winners", [r["n_winners"] for r in rows], "least-leaking releases"),
              ("u_star", [r["u_star_emp"] for r in rows], r"empirical $U^\star(\tau)$")]
    title = f"The price of universality, measured ({config} attacker)"
    if backend == "plotly":
        from plotly.subplots import make_subplots
        fig = make_subplots(rows=1, cols=3, shared_xaxes=True, horizontal_spacing=0.07,
                            subplot_titles=[p[2] for p in panels])
        for k, (_, v, lab) in enumerate(panels):
            fig.add_scatter(x=tau, y=v, mode="lines+markers", showlegend=False,
                            line=dict(color=t["series"][0], width=2.5), marker=dict(size=8),
                            customdata=[[r["best"], r["n_feasible"]] for r in rows],
                            hovertemplate="τ = %{x:.2f}<br>" + _HOVER[k] + " = %{y:.3f}<br>best single release: "
                                          "%{customdata[0]}<br>feasible releases: %{customdata[1]}<extra></extra>",
                            row=1, col=k + 1)
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=t["ink2"], dash="dot", width=1),
                        showlegend=False, hoverinfo="skip", row=1, col=3)
        fig.update_layout(**S.plotly_layout(t, title, height=430))
        fig.update_xaxes(title=r"utility level $\tau$")
        return S.finish(fig, path)
    plt = _plt()
    with S.mpl(theme) as t:
        fig, axs = plt.subplots(1, 3, figsize=(16, 5.2))
        labels = ["price (largest excess of the best release)", "releases least leaking on some target",
                  r"empirical $U^\star(\tau)$"]
        for ax, (_, v, _), lab in zip(axs, panels, labels):
            ax.plot(tau, v, "-o", color=t["series"][0], ms=6, mec=t["surface"], mew=1.5)
            ax.set_title(lab, fontsize=S.SIZE["base"] + 1)
            ax.set_xlabel(r"utility level $\tau$")
            ax.grid()
            ax.set_axisbelow(True)
        axs[2].plot([0, 1], [0, 1], ls=":", color=t["ink2"], lw=1.2)
        axs[2].text(0.16, 0.03, r"$U = \tau$", color=t["ink2"])
        axs[1].yaxis.get_major_locator().set_params(integer=True)
        fig.suptitle(title, x=0.01, ha="left", weight="semibold")
        S.layout(fig)
        return S.finish(fig, path)


# ------------------------------------------------------------------------------- delta sweep
def delta_sweep(result, config="paper", tau=0.7, backend="matplotlib", theme="light", path=None):
    """Share of tau that the best single release keeps when it may exceed the per-target best
    leakage by delta (all targets)."""
    S.check_backend(backend)
    t = S.theme(theme)
    rows = result.delta_sweep(config, tau=tau)
    d = [r["delta"] for r in rows]
    v = [r["u_star_over_tau"] for r in rows]
    title = f"Tolerating a little leakage, at $\\tau = {tau}$ ({config} attacker)"
    if backend == "plotly":
        import plotly.graph_objects as go
        fig = go.Figure(go.Scatter(x=d, y=v, mode="lines+markers", line=dict(color=t["series"][0], width=3),
                                   marker=dict(size=10), hovertemplate="δ = %{x}<br>U*/τ = %{y:.2f}<extra></extra>"))
        fig.add_hline(y=1, line=dict(color=t["ink2"], dash="dot"))
        fig.update_layout(**S.plotly_layout(t, title, height=430))
        fig.update_xaxes(title=r"tolerance $\delta$")
        fig.update_yaxes(title=r"$U^\star / \tau$")
        return S.finish(fig, path)
    plt = _plt()
    with S.mpl(theme) as t:
        fig, ax = plt.subplots(figsize=(9, 5.4))
        ax.plot(d, v, "-o", color=t["series"][0], ms=8, mec=t["surface"], mew=1.5)
        ax.axhline(1, ls=":", color=t["ink2"], lw=1.2)
        ax.text(d[0], 1.02, r"$U^\star = \tau$", ha="left", va="bottom", color=t["ink2"])
        ax.annotate(f"{v[-1]:.2f}", (d[-1], v[-1]), textcoords="offset points", xytext=(8, 0), va="center")
        ax.set_xlabel(r"tolerance $\delta$ on every target")
        ax.set_ylabel(r"$U^\star / \tau$ of the best single release")
        ax.set_ylim(0, max(1.15, max(v) * 1.1))
        ax.grid()
        ax.set_axisbelow(True)
        ax.set_title(title)
        S.layout(fig)
        return S.finish(fig, path)


# --------------------------------------------------------------------------------- stability
def stability(result, reference="paper", backend="matplotlib", theme="light", path=None):
    """For the pairs of releases and targets that the paper's attacker separates by more than
    0.01, the share that each other attacker orders the same way, ties, or reverses."""
    S.check_backend(backend)
    t = S.theme(theme)
    st = result.stability(reference)
    names = list(st)
    parts = [("agree", t["series"][0]), ("tie", t["seq"][2]), ("reverse", t["series"][1])]
    title = f"Do other attackers order the releases as the {reference} attacker does?"
    if backend == "plotly":
        import plotly.graph_objects as go
        fig = go.Figure()
        for k, c in parts:
            fig.add_bar(y=names, x=[st[n][k] for n in names], orientation="h", name=k, width=0.55,
                        marker=dict(color=c), customdata=[st[n]["n"] for n in names],
                        hovertemplate="<b>%{y}</b><br>" + k + ": %{x:.1%} of %{customdata} pairs<extra></extra>")
        fig.update_layout(**S.plotly_layout(t, title, height=140 + 46 * len(names), barmode="stack"))
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        return S.finish(fig, path)
    plt = _plt()
    with S.mpl(theme) as t:
        fig, ax = plt.subplots(figsize=(11, 1.8 + 0.6 * len(names)))
        y = np.arange(len(names))[::-1]
        left = np.zeros(len(names))
        for k, c in parts:
            v = np.array([st[n][k] for n in names])
            ax.barh(y, v, left=left, height=0.55, color=c, label=k, edgecolor=t["surface"], lw=2)
            for yi, l0, vi in zip(y, left, v):
                if vi > 0.08:
                    ax.text(l0 + vi / 2, yi, _pct(vi), ha="center", va="center", color=S.ink_on(c),
                            fontsize=S.SIZE["small"])
            left += v
        ax.set_yticks(y)
        ax.set_yticklabels([f"{n}  ($n = {st[n]['n']}$)" for n in names])
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: S.t(f"{v:.0%}")))
        ax.spines["left"].set_visible(False)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3)
        ax.set_title(title, pad=34)
        S.layout(fig)
        return S.finish(fig, path)


# -------------------------------------------------------------------- price of universality
def price_of_universality(w0: float = 0.5, n_points: int = 49, backend="matplotlib", theme="light",
                          path=None):
    """Theory for a binary decision with deterministic labels and class mass ``w0``: the best
    universally safe utility U*_pi(tau) against codes of the quotient (exact, Theorem 5), and
    U*(tau) against all encoders, 0 below sufficiency (Theorem 2), both relative to I(X;Y)."""
    S.check_backend(backend)
    from .price import _binary_phi, binary_price
    t = S.theme(theme)
    I = _binary_phi((1.0, 0.0), (0.0, 1.0), w0)[1]
    fr = np.linspace(0.02, 0.98, n_points)
    u = np.array([binary_price(f * I, w0)["utility"] / I for f in fr])
    title = f"The price of universality (binary decision, class mass $w = {w0:.3f}$)"
    if backend == "plotly":
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name=r"$U = \tau$", line=dict(color=t["ink2"], dash="dot", width=1))
        fig.add_scatter(x=fr, y=u, mode="lines", name=r"exact $U^\star_\pi(\tau)$: codes of the quotient (Theorem 5)",
                        line=dict(color=t["series"][0], width=3),
                        hovertemplate="τ/I = %{x:.2f}<br>U*_π/I = %{y:.3f}<extra></extra>")
        fig.add_scatter(x=[0, 0.985], y=[0, 0], mode="lines", name=r"$U^\star(\tau)$: all encoders (Theorem 2)",
                        line=dict(color=t["series"][2], width=3))
        fig.add_scatter(x=[1], y=[1], mode="markers", showlegend=False, marker=dict(size=12, color=t["series"][2]))
        fig.update_layout(**S.plotly_layout(t, title, height=520))
        fig.update_xaxes(title=r"$\tau / I(X;Y)$", range=[0, 1.03])
        fig.update_yaxes(title=r"$U^\star / I(X;Y)$", range=[-0.03, 1.05])
        return S.finish(fig, path)
    plt = _plt()
    with S.mpl(theme) as t:
        fig, ax = plt.subplots(figsize=(9.5, 6.4))
        ax.plot([0, 1], [0, 1], ls=":", color=t["ink2"], lw=1.2)
        ax.text(0.30, 0.345, r"$U = \tau$", color=t["ink2"], rotation=33)
        ax.plot(fr, u, color=t["series"][0], lw=2.8, label=r"exact $U^\star_\pi(\tau)$: codes of the quotient (Theorem 5)")
        ax.plot([0, 0.985], [0, 0], color=t["series"][2], lw=2.8, label=r"$U^\star(\tau)$: all encoders (Theorem 2)")
        ax.plot([1], [1], "o", ms=10, color=t["series"][2], zorder=5)
        ax.plot([1], [0], "o", ms=10, mfc=t["surface"], mec=t["series"][2], mew=2, zorder=5)
        ax.annotate("jumps to $I$\nat sufficiency", xy=(1, 0.97), xytext=(0.84, 0.22), ha="center",
                    arrowprops=dict(arrowstyle="-", color=t["ink2"], lw=1))
        ax.set_xlim(0, 1.03)
        ax.set_ylim(-0.03, 1.06)
        ax.set_xlabel(r"utility level of the alternatives, $\tau / I(X;Y)$")
        ax.set_ylabel(r"best universally safe utility, $U^\star / I(X;Y)$")
        ax.grid()
        ax.set_axisbelow(True)
        ax.legend(loc="upper left")
        ax.set_title(title)
        S.layout(fig)
        return S.finish(fig, path)


# ----------------------------------------------------------------------------------- concept
def concept(theme="light", path=None):
    """The phase transition in one picture (Figure 1 of the paper): (a) at sufficiency, one
    safest release, the quotient; (b) below sufficiency, equally useful releases protect
    different people."""
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
    plt = _plt()
    with S.mpl(theme) as t:
        C = dict(zip("ABC", t["series"]))
        hid = t["empty"]
        people = ["A", "B", "A", "C", "B", "C", "A", "B"]
        R = 0.25
        fs = S.SIZE["base"]

        def person(ax, x, y, cls, hidden=False, label=None):
            ax.add_patch(Circle((x, y), R, facecolor=hid if hidden else C[cls], edgecolor=t["surface"],
                                lw=1.5, zorder=3))
            if hidden:
                ax.text(x, y, "?", ha="center", va="center", fontsize=fs - 1, color=t["ink2"], zorder=4)
            elif label is not None:
                ax.text(x, y, label, ha="center", va="center", fontsize=fs - 2, color="#ffffff", zorder=4)

        fig, axes = plt.subplots(1, 2, figsize=(16, 7.4))
        for ax in axes:
            ax.set_xlim(-0.5, 5.6)
            ax.set_ylim(-1.45, 3.5)
            ax.set_aspect("equal")
            ax.axis("off")
        xs = [0.66 * i for i in range(8)]
        ax = axes[0]
        ax.text(-0.45, 3.25, "(a) At sufficiency: one safest release", fontsize=fs + 3, weight="semibold")
        for i, (x, c) in enumerate(zip(xs, people)):
            person(ax, x, 2.5, c, label=str(i + 1))
        ax.text(-0.45, 1.95, "people (inputs); colour = the answer the task needs", color=t["ink2"])
        ax.add_patch(FancyArrowPatch((2.3, 1.75), (2.3, 1.15), arrowstyle="-|>", mutation_scale=16,
                                     lw=1.4, color=t["ink2"]))
        ax.text(2.45, 1.42, r"release the quotient $\pi_Y$", color=t["ink2"])
        for x, c in zip((0.5, 2.3, 4.1), "ABC"):
            ax.add_patch(FancyBboxPatch((x - 0.66, 0.55), 1.32, 0.5, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        facecolor=C[c], alpha=0.22, edgecolor=C[c], lw=1.5))
            ax.text(x, 0.8, f"answer {c}", ha="center", va="center")
        ax.text(-0.45, 0.2, "Same answer ⇒ indistinguishable. Whatever the\nattacker targets (age, identity, …),"
                " it learns\nat most the answer.", va="top", linespacing=1.4)
        ax.text(-0.45, -0.95, "No equally useful release is safer for anyone.", va="top", weight="semibold")
        ax = axes[1]
        ax.text(-0.45, 3.25, "(b) Below sufficiency: no universal winner", fontsize=fs + 3, weight="semibold")
        for i, (x, c) in enumerate(zip(xs, people)):
            person(ax, x, 2.5, c, label=str(i + 1))
        ax.add_patch(FancyBboxPatch((xs[5] + 0.36, 2.17), xs[7] - xs[5] - 0.07, 0.66,
                                    boxstyle="round,pad=0.02,rounding_size=0.1", facecolor="none",
                                    edgecolor=C["B"], lw=1.8, ls=(0, (3, 2)), zorder=5))
        ax.text(-0.45, 1.95, "dashed: a subgroup defined by features the task ignores", color=t["ink2"])
        ax.text(-0.45, 1.5, "$E$: hide the answer at random", weight="semibold", va="center")
        for i, (x, c) in enumerate(zip(xs, people)):
            person(ax, x, 1.05, c, hidden=i in (1, 4, 7))
        ax.text(-0.45, 0.55, "$Z_A$: hide the answer for the subgroup", weight="semibold", va="center")
        for i, (x, c) in enumerate(zip(xs, people)):
            person(ax, x, 0.1, c, hidden=i in (6, 7))
        ax.text(-0.45, -0.4, "Same utility, different victims: $Z_A$ reveals who is\nin the subgroup, "
                "$E$ reveals answers inside it.", va="top", linespacing=1.4)
        ax.text(-0.45, -1.05, "Neither is safer on every attribute.", va="top", weight="semibold")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.05)
        S._tex_texts(fig)
        return S.finish(fig, path)
