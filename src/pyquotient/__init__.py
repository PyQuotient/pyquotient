"""pyquotient: the methods of "Universal Privacy Is All-or-Nothing" as a library.

* ``discrete``: exact comparisons of releases on finite tasks (Proposition 1, Theorem 1,
  Le Cam deficiency);
* ``price``: the price of universality (Theorems 2-5, Table 3);
* ``certificates``: certified hard codes and learned quotients (Propositions 2 and 3,
  exact re-identification rate of Appendix I);
* ``releases`` and ``witnesses``: the releases and held-out targets of the experiments;
* ``attackers``: the attacker families and leakage estimates of Appendices F and I;
* ``analysis``: the analyses of Section 5 and Appendix I;
* ``Audit``: runs the attackers on a set of releases and gathers the analyses.
"""
__version__ = "0.1.0"

from . import analysis, attackers, certificates, discrete, info, price, releases, witnesses  # noqa: E402
from .audit import Audit, AuditResult  # noqa: E402
from .discrete import DiscreteTask, compare_releases, deficiency, is_garbling  # noqa: E402

__all__ = ["Audit", "AuditResult", "DiscreteTask", "deficiency", "is_garbling", "compare_releases",
           "analysis", "attackers", "certificates", "discrete", "info", "price", "releases", "witnesses",
           "__version__"]
