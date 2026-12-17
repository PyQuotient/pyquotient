"""The README is also the PyPI page, which renders neither LaTeX nor relative image paths.
Formulas go in Unicode there (LaTeX is for the documentation site), images by absolute URL."""
import os
import re

README = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "README.md")


def test_readme_renders_on_pypi():
    with open(README, encoding="utf-8") as fh:
        text = fh.read()
    prose = re.sub(r"```.*?```", "", text, flags=re.S)        # code blocks may hold anything
    assert not re.search(r"\$[^\s$][^$]*\$", prose), "LaTeX math in the README: use Unicode"
    for src in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", prose):
        assert src.startswith("https://"), f"relative image path in the README: {src}"
