# Fidelity to the paper

`pyquotient` implements the paper and nothing else. The attackers, the release constructions,
the witnesses and the analyses are ported from the scripts of the paper's supplementary
material, with the same seeds, settings and formulas ([where each function comes from](methods.md)).

The test suite checks this in three ways:

| Test | What it checks |
|---|---|
| `tests/test_code_parity.py` | runs the paper's scripts and `pyquotient` on the same data; attackers, hard codes, derived codes and witnesses must be identical |
| `tests/test_paper_parity.py` | applies `pyquotient.analysis` to the saved results of the paper; the published summaries must be recovered to $10^{-12}$ on the nine datasets and six attacker configurations |
| `tests/test_price.py` | reproduces Table 3 to $10^{-12}$ |

The parity tests need the paper's code and results and are skipped otherwise. Point
`PYQUOTIENT_PAPER_CODE` and `PYQUOTIENT_PAPER_RESULTS` to them to run the tests.

## One difference

The paper's runs train the encoders, so their seeds re-train encoders and re-draw every split.
`Audit` takes the releases as given: its seeds re-train the attackers and re-draw their
validation part only.

## One added check

`Audit` refuses a decision or a target that is constant on the test split, whose normalised
leakage $I(Z;S)/H(S)$ is undefined. This case never occurs in the paper's experiments: the
smallest target entropy on a test split is 0.087 nats.
