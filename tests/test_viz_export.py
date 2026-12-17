"""Figures (both backends, LaTeX mode when a TeX installation is present) and the Markdown and
LaTeX exports of an audit."""
import shutil
import subprocess

import pytest

pytest.importorskip("torch")
mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
from pyquotient import Audit, viz  # noqa: E402
from test_audit import pipeline  # noqa: E402


@pytest.fixture(scope="module")
def res():
    rel, y, targets, att, test = pipeline()
    groups = dict(embedding=["plain"], posterior=["posterior"],
                  hard_code=[k for k in rel if k.startswith("quotient_K")])
    return Audit(rel, y, targets, att, test, attackers=("mlp_ref", "plugin", "linear"),
                 groups=groups).run()


CHARTS = ["leakage_utility", "leakage_matrix", "headline", "price_curve", "delta_sweep", "stability"]


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_matplotlib(res, tmp_path, theme):
    import matplotlib.pyplot as plt
    for name in CHARTS:
        out = tmp_path / f"{name}.png"
        getattr(viz, name)(res, theme=theme, path=str(out))
        assert out.stat().st_size > 0, name
        plt.close("all")
    viz.price_of_universality(0.5, theme=theme, path=str(tmp_path / "price.png"))
    viz.concept(theme=theme, path=str(tmp_path / "concept.png"))
    assert (tmp_path / "price.png").stat().st_size > 0 and (tmp_path / "concept.png").stat().st_size > 0


def test_plotly(res, tmp_path):
    pytest.importorskip("plotly")
    for name in CHARTS:
        out = tmp_path / f"{name}.html"
        getattr(viz, name)(res, backend="plotly", path=str(out))
        assert "plotly" in out.read_text(), name
    viz.price_of_universality(0.5, backend="plotly", path=str(tmp_path / "price.html"))


def test_backend_checked(res):
    with pytest.raises(ValueError):
        viz.headline(res, backend="bokeh")


@pytest.mark.skipif(not (shutil.which("latex") and shutil.which("dvipng")), reason="no TeX installation")
def test_tex(tmp_path):
    import matplotlib.pyplot as plt
    viz.use_tex(True)
    try:
        viz.price_of_universality(0.5, path=str(tmp_path / "p.pdf"))
    finally:
        viz.use_tex(None)
        plt.close("all")
    assert (tmp_path / "p.pdf").stat().st_size > 0


def test_markdown(res, tmp_path):
    md = res.to_markdown(str(tmp_path / "r.md"))
    assert md == (tmp_path / "r.md").read_text()
    assert md.count("\n|") >= len(res.settings["releases"]) + 1
    assert "$I(Z;S)/H(S)$" in md


def test_latex(res, tmp_path):
    tex = res.to_latex(str(tmp_path / "r.tex"), label="tab:q")
    assert r"\begin{table}" in tex and r"\label{tab:q}" in tex and r"\toprule" in tex
    if not shutil.which("pdflatex"):
        pytest.skip("no pdflatex")
    doc = tmp_path / "d.tex"
    doc.write_text(r"\documentclass{article}\usepackage{booktabs,amsmath}\begin{document}"
                   + tex + r"\end{document}")
    run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", doc.name],
                         cwd=tmp_path, capture_output=True)
    assert run.returncode == 0, run.stdout.decode()[-2000:]


def test_plotly_formulas():
    from pyquotient._style import ptex
    assert ptex(r"Gaussian inputs: $\kappa_A$ of the value") == r"$\text{Gaussian inputs: }\kappa_A\text{ of the value}$"
    assert ptex(r"$U^\star / \tau$") == r"$U^\star / \tau$"
    assert ptex("no formula") == "no formula"


def test_tex_escapes():
    from pyquotient import _style as S
    S.use_tex(False)
    assert S.t("a & b_1") == "a & b_1"
    if S._tex_available():
        S.use_tex(True)
        assert S.t("a & b_1 $x_1$ ✓") == r"a \& b\_1 $x_1$ $\checkmark$"
    S.use_tex(None)
