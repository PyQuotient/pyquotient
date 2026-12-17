# Installation

```bash
pip install pyquotient
```

Requirements: Python 3.10 or later, NumPy, SciPy, scikit-learn and PyTorch (installed
automatically). A GPU is used if PyTorch sees one; everything also runs on CPU.

From source, with the tests:

```bash
git clone https://github.com/PyQuotient/pyquotient
cd pyquotient
pip install -e ".[test]"
pytest
```

Check the installation:

```bash
pyquotient --version
pyquotient price --counts 351,217,418,818,426,298,180
```

The second command prints the collapse thresholds of the Cora label marginal (Table 3 of the
paper): universal safety against codes of the quotient has zero utility below 94.5 % of the
label information.
