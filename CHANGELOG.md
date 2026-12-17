# Changelog

## 0.1.1

Fix: the below-sufficiency statistics (`AuditResult.price_curve`, the "tau = 0.7" line of the
report and `viz.price_curve`) now use all targets, natural and witnesses, as the "at tau = 0.7"
columns of Table 2 of the paper. Version 0.1.0 used the natural targets only by default, which
hides the witnesses on which no single release wins. `price_curve(natural_only=True)` keeps the
previous behaviour. The report now states which targets each mean leakage is taken over.
`requires-python` is `>=3.10`, as the paper's code. CI actions updated to Node 24.

## 0.1.0

First release: exact comparisons and price of universality (Propositions 1-3, Theorems 1-5,
Table 3), the paper's releases, witnesses, attackers and analyses, the `Audit` report, and the
command line.

Figures and exports: `pyquotient.viz` (leakage against utility, leakage matrix, headline, measured
price, tolerance sweep, attacker stability, exact price of a binary decision, concept figure),
static with matplotlib or interactive with plotly (`pip install "pyquotient[viz]"`); `AuditResult.to_markdown` and `AuditResult.to_latex`.
