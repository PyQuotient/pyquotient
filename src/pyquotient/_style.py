"""Shared look of the figures: palette, type sizes, and the two backends.

matplotlib (static PNG/SVG/PDF, for papers and documentation) and plotly (interactive, with
hover, for notebooks and HTML reports) draw the same charts from the same numbers.

Palette: the first three categorical slots (blue, orange, aqua) are a set validated for colour
vision deficiency on every pair, in light and in dark mode; a single-hue blue ramp encodes
magnitude; status colours (good, critical) only ever come with a label or an icon.
Text is at least 12 pt at the default size, so that a figure stays readable when it is scaled
to the width of a page or a screen.
"""
from __future__ import annotations

import re
import shutil
from contextlib import contextmanager

THEMES = {
    "light": dict(surface="#ffffff", plane="#f9f9f9", ink="#191919", ink2="#666666",
                  grid="#e7e7e7", axis="#c2c2c2",
                  series=["#257de0", "#f47230", "#00b894"],
                  seq=["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
                       "#1757ac", "#0e3d7e"],
                  good="#0aac23", critical="#dc3c3d", warning="#fbb315", empty="#f3f3f3"),
    "dark": dict(surface="#191919", plane="#0b0b0b", ink="#efefef", ink2="#9c9c9c",
                 grid="#303030", axis="#474747",
                 series=["#338ced", "#e76624", "#00a888"],
                 seq=["#191919", "#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1",
                      "#9dc8f7", "#cce3fd"],
                 good="#0aac23", critical="#dc3c3d", warning="#fbb315", empty="#262626"),
}
FONT = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]     # fallback per glyph (✓, ✗, ∞)
SIZE = dict(base=13, small=12, title=15)
_TEX = {"on": None}         # None: LaTeX when a TeX installation is found


def _tex_available() -> bool:
    return bool(shutil.which("latex") and shutil.which("dvipng"))


def use_tex(on: bool | None = True):
    """Typeset the matplotlib figures with LaTeX (``True``), with matplotlib's mathtext
    (``False``), or with LaTeX whenever ``latex`` and ``dvipng`` are on the PATH (``None``, the
    default)."""
    if on and not _tex_available():
        raise RuntimeError("use_tex needs latex and dvipng on the PATH")
    _TEX["on"] = None if on is None else bool(on)


def tex_on() -> bool:
    if _TEX["on"] is None:
        _TEX["on"] = _tex_available()
    return _TEX["on"]


_SPECIAL = re.compile(r"([%&#_{}])")
_SYMBOLS = {"✓": r"$\checkmark$", "✗": r"$\times$", "×": r"$\times$", "∞": r"$\infty$",
            "‖": r"$\|$", "−": "-", "•": r"$\bullet$", "⇒": r"$\Rightarrow$", "…": r"\ldots{}",
            "≤": r"$\leq$", "≥": r"$\geq$", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def t(s: str) -> str:
    """Text for a figure: in LaTeX mode, escape the special characters outside $...$ and set the
    symbols as mathematics (math is kept as is)."""
    if not tex_on() or not isinstance(s, str):
        return s
    parts = s.split("$")
    for i in range(0, len(parts), 2):
        p = _SPECIAL.sub(r"\\\1", parts[i])
        parts[i] = "".join(_SYMBOLS.get(c, c) for c in p)
    return "$".join(parts)


def theme(name: str = "light") -> dict:
    if name not in THEMES:
        raise ValueError(f"theme must be one of {sorted(THEMES)}")
    return THEMES[name]


def check_backend(backend: str):
    if backend not in ("matplotlib", "plotly"):
        raise ValueError("backend must be 'matplotlib' or 'plotly'")


# ------------------------------------------------------------------------------ matplotlib
@contextmanager
def mpl(theme_name: str = "light", scale: float = 1.0):
    """rcParams for one figure: sans type at 13 pt, recessive hairline grid and axes."""
    import matplotlib as mplib
    t = theme(theme_name)
    rc = {
        "font.family": FONT,
        "font.size": SIZE["base"] * scale, "axes.titlesize": SIZE["title"] * scale,
        "axes.labelsize": SIZE["base"] * scale, "xtick.labelsize": SIZE["small"] * scale,
        "ytick.labelsize": SIZE["small"] * scale, "legend.fontsize": SIZE["small"] * scale,
        "figure.titlesize": SIZE["title"] * scale,
        "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 12,
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"], "text.color": t["ink"], "axes.labelcolor": t["ink2"],
        "axes.edgecolor": t["axis"], "xtick.color": t["ink2"], "ytick.color": t["ink2"],
        "axes.grid": False, "grid.color": t["grid"], "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
        "lines.linewidth": 2.2, "lines.solid_capstyle": "round", "legend.frameon": False,
        "svg.fonttype": "none", "pdf.fonttype": 42, "mathtext.fontset": "cm",
    }
    if tex_on():                            # Helvetica text, Computer Modern mathematics
        rc.update({"text.usetex": True, "font.family": "sans-serif", "font.sans-serif": ["Helvetica"],
                   "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{amsmath,amssymb}"
                                          r"\DeclareMathAlphabet{\mathhv}{T1}{phv}{m}{n}"
                                          r"\renewcommand{\mathdefault}[1]{\mathhv{#1}}",  # tick numbers in Helvetica
                   "axes.titleweight": "normal"})
    with mplib.rc_context(rc):
        yield t


def seq_cmap(t: dict):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq", t["seq"])


def ink_on(fill_hex: str) -> str:
    """White or near-black label on a fill, by the fill's luminance."""
    h = fill_hex.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#0b0b0b" if lum > 0.55 else "#ffffff"


def _tex_texts(fig):
    if tex_on() and not hasattr(fig, "write_html"):
        from matplotlib.text import Text
        from matplotlib.ticker import FixedFormatter, FuncFormatter
        for txt in fig.findobj(Text):        # once per text: layout() and finish() both call this
            if getattr(txt, "_tex_text", None) != txt.get_text():
                txt.set_text(t(txt.get_text()))
                txt._tex_text = txt.get_text()
        for ax in fig.axes:                  # labels from set_*ticklabels are redrawn from these
            for axis in (ax.xaxis, ax.yaxis):
                f = axis.get_major_formatter()
                if isinstance(f, (FixedFormatter, FuncFormatter)) and not getattr(f, "_tex_done", False):
                    g = FuncFormatter(lambda x, pos, f=f: t(f(x, pos)))
                    g._tex_done = True
                    axis.set_major_formatter(g)


def layout(fig, **kw):
    """tight_layout, after the texts are made safe for LaTeX (in LaTeX mode)."""
    _tex_texts(fig)
    fig.tight_layout(**kw)


def finish(fig, path: str | None = None, dpi: int = 150):
    """Lay out, save if ``path`` is given (format from its extension), return the figure."""
    _tex_texts(fig)
    if hasattr(fig, "write_html"):
        _plotly_tex(fig)
    if path:
        if hasattr(fig, "write_html"):                     # plotly
            if path.endswith(".html"):
                fig.write_html(path, include_plotlyjs="cdn", include_mathjax="cdn")
            else:
                fig.write_image(path)                      # needs kaleido
        else:
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------------- plotly
def ptex(s):
    """Text for plotly: a string with formulas becomes one formula (plotly typesets a text with
    MathJax only when all of it is between $...$); the words go in \\text{}."""
    if not isinstance(s, str) or s.count("$") < 2 or (s.startswith("$") and s.endswith("$")
                                                        and s.count("$") == 2):
        return s
    parts = s.split("$")
    out = []
    for i, p in enumerate(parts):
        if i % 2:
            out.append(p)
        elif p:
            out.append(r"\text{" + p.replace("{", r"\{").replace("}", r"\}") + "}")
    return "$" + "".join(out) + "$"


def _plotly_tex(fig):
    """Every title, axis title, annotation and legend entry of a plotly figure through ptex."""
    lay = fig.layout
    if lay.title and lay.title.text:
        lay.title.text = ptex(lay.title.text)
    for name in dir(lay):
        if name.startswith(("xaxis", "yaxis")):
            ax = getattr(lay, name, None)
            if ax is not None and getattr(ax, "title", None) is not None and ax.title.text:
                ax.title.text = ptex(ax.title.text)
    for a in lay.annotations or ():
        a.text = ptex(a.text)
    for tr in fig.data:
        if getattr(tr, "name", None):
            tr.name = ptex(tr.name)
        cb = getattr(getattr(tr, "marker", None), "colorbar", None) or getattr(tr, "colorbar", None)
        if cb is not None and cb.title is not None and cb.title.text:
            cb.title.text = ptex(cb.title.text)


def plotly_layout(t: dict, title: str = "", height: int | None = None, **kw) -> dict:
    axis = dict(gridcolor=t["grid"], linecolor=t["axis"], zeroline=False, ticks="",
                tickfont=dict(size=SIZE["small"] + 1, color=t["ink2"]),
                title=dict(font=dict(size=SIZE["base"] + 1, color=t["ink2"])))
    lay = dict(template="none", paper_bgcolor=t["surface"], plot_bgcolor=t["surface"],
               font=dict(family=", ".join(FONT), size=SIZE["base"] + 1, color=t["ink"]),
               title=dict(text=title, x=0, xanchor="left", font=dict(size=SIZE["title"] + 3)),
               margin=dict(l=20, r=20, t=70 if title else 30, b=40),
               hoverlabel=dict(bgcolor=t["surface"], bordercolor=t["axis"],
                               font=dict(color=t["ink"], size=SIZE["base"])),
               legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=SIZE["base"])),
               xaxis=dict(axis), yaxis=dict(axis))
    if height:
        lay["height"] = height
    lay.update(kw)
    return lay


def plotly_seq(t: dict) -> list:
    n = len(t["seq"]) - 1
    return [[i / n, c] for i, c in enumerate(t["seq"])]
