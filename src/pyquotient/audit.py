"""Run the paper's attackers on a set of releases and gather the paper's analyses.

``Audit`` attacks every release with every attacker family (``pyquotient.attackers``), for
one or several seeds, and returns an ``AuditResult`` whose methods are the analyses of
``pyquotient.analysis``. Nothing is computed that the paper does not compute.

Differences from the paper's runs, by construction of a library: the releases are given by
the user, so the seeds re-train the attackers and re-draw their validation part, but do not
re-train the encoders or re-draw the attacker and test splits.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from . import __version__
from . import analysis as A
from .attackers import attack
from .certificates import cell_certificate, cells, reid_bayes_rate, reid_bound
from .price import collapse_table

__all__ = ["Audit", "AuditResult"]


def _is_code(v) -> bool:
    v = np.asarray(v)
    return v.ndim == 1 and (np.issubdtype(v.dtype, np.integer) or np.issubdtype(v.dtype, np.bool_))


@dataclass
class AuditResult:
    runs: list
    settings: dict = field(default_factory=dict)
    certificates: dict = field(default_factory=dict)
    theory: dict = field(default_factory=dict)

    # -------------------------------------------------------------- analyses
    def configs(self) -> list:
        return A.available_configs(self.runs)

    def pool(self, config="paper", clip=True) -> dict:
        return A.pool(self.runs, config, clip)

    def headline(self, config="paper", clip=False) -> dict:
        s = self.settings
        return A.headline(self.pool(config, clip), s["embedding"], s["posterior"], s.get("finest_code"))

    def price_curve(self, config="paper", clip=True, natural_only=False) -> list:
        """Below-sufficiency statistics per tau. All targets (natural and witnesses), as in the
        'at tau = 0.7' columns of Table 2; ``natural_only=True`` restricts to the natural targets."""
        P = self.pool(config, clip)
        return A.price_curve(P, A.natural_targets(P) if natural_only else None)

    def delta_sweep(self, config="paper", clip=True, tau=0.7) -> list:
        return A.delta_sweep(self.pool(config, clip), tau)

    def stability(self, reference="paper") -> dict:
        Pr = self.pool(reference, False)
        return {c: A.stability(Pr, self.pool(c, False)) for c in self.configs() if c != reference}

    def task_table(self, groups: dict | None = None) -> dict:
        groups = groups or self.settings.get("groups") or {n: [n] for n in self.settings["releases"]}
        return A.task_table(self.runs, groups, self.settings["embedding"])

    def witness_table(self, config="paper", clip=True) -> dict:
        return A.witness_table(self.pool(config, clip))

    # -------------------------------------------------------------- export
    def to_dict(self) -> dict:
        return _jsonable(dict(settings=self.settings, certificates=self.certificates, theory=self.theory,
                              runs=self.runs))

    def to_json(self, path=None) -> str:
        s = json.dumps(self.to_dict(), indent=1)
        if path:
            with open(path, "w") as f:
                f.write(s)
        return s

    @classmethod
    def from_json(cls, path) -> "AuditResult":
        d = json.load(open(path))
        return cls(runs=d["runs"], settings=d["settings"], certificates=d["certificates"], theory=d["theory"])

    def summary(self) -> str:
        from .report import render_text
        return render_text(self)

    def to_markdown(self, path=None, config="paper") -> str:
        """Releases table and headline in Markdown, formulas in ``$...$``."""
        from .report import render_markdown
        out = render_markdown(self, config)
        if path:
            with open(path, "w") as f:
                f.write(out)
        return out

    def to_latex(self, path=None, label=None) -> str:
        """Releases table as a LaTeX table (booktabs)."""
        from .report import render_latex
        out = render_latex(self, label)
        if path:
            with open(path, "w") as f:
                f.write(out)
        return out

    def to_html(self, path=None) -> str:
        from .report import render_html
        html = render_html(self)
        if path:
            with open(path, "w") as f:
                f.write(html)
        return html


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


class Audit:
    """Attack releases of the same records with the paper's attackers.

    Parameters
    ----------
    releases : dict name -> array
        One row per record. Integer 1-D arrays are treated as discrete codes (one-hot, attacked
        by ``mlp_ref`` and ``plugin``), everything else as continuous releases (standardised,
        attacked by ``mlp_ref``, ``linear``, ``mlp_indep``, ``knn``, ``gbdt``). Override with
        ``discrete``.
    y : array
        Decision labels.
    targets : dict name -> integer array
        Held-out targets (see ``pyquotient.witnesses``).
    att, test : index arrays
        Attacker split (85 % training, 15 % validation) and test split, as in the paper.
    embedding, posterior : str
        Names of the embedding and of the posterior computed from it (Section 5 comparison).
    families : dict name -> family label, optional
        Default: the prefix of the name before the first underscore, as in the paper's code.
    attackers : tuple of family names, optional
        Default: all the families of Appendix I. ``("mlp_ref",)`` gives the paper's main
        attacker only (Section 5).
    seeds : tuple of int
    groups : dict, optional
        Groups of releases for the matched comparison (Tables 6 and 10).
    """

    def __init__(self, releases: dict, y, targets: dict, att, test, embedding="plain", posterior="posterior",
                 discrete: dict | None = None, families: dict | None = None, attackers=None, seeds=(0,),
                 groups: dict | None = None, finest_code: str | None = None):
        self.releases = {k: np.asarray(v) for k, v in releases.items()}
        self.y = np.asarray(y).astype(int)
        self.targets = {k: np.asarray(v).astype(int) for k, v in targets.items()}
        n = len(self.y)
        for k, v in list(self.releases.items()) + list(self.targets.items()):
            if len(v) != n:
                raise ValueError(f"'{k}' has {len(v)} rows, y has {n}")
        for k in (embedding, posterior):
            if k not in self.releases:
                raise ValueError(f"'{k}' is not one of the releases")
        self.att, self.test = np.asarray(att), np.asarray(test)
        for k, v in [("y", self.y)] + list(self.targets.items()):
            if len(np.unique(v[self.test])) < 2:
                raise ValueError(f"'{k}' is constant on the test split: H = 0 there, so its normalised "
                                 f"leakage I(Z;S)/H(S) is undefined; remove it")
        self.embedding, self.posterior = embedding, posterior
        self.discrete = {k: _is_code(v) for k, v in self.releases.items()}
        self.discrete.update(discrete or {})
        self.families = {k: k.split("_")[0] for k in self.releases}
        self.families.update(families or {})
        self.attackers = attackers
        self.seeds = tuple(seeds)
        self.groups = groups
        self.finest_code = finest_code

    def run(self, verbose: bool = False) -> AuditResult:
        names = ["__Y__"] + list(self.targets)
        labels = [self.y] + [self.targets[k] for k in self.targets]
        runs = []
        for seed in self.seeds:
            reps = []
            for name, R in self.releases.items():
                if verbose:
                    print(f"seed {seed}: {name}", flush=True)
                a = attack(R, labels, self.att, self.test, seed, self.discrete[name], self.attackers)
                a.update(name=name, family=self.families[name])
                reps.append(a)
            runs.append(dict(seed=seed, names=names, reps=reps))
        res = AuditResult(runs=runs, settings=dict(
            version=__version__, releases=list(self.releases), targets=list(self.targets),
            embedding=self.embedding, posterior=self.posterior, finest_code=self.finest_code,
            seeds=list(self.seeds), attackers=list(self.attackers) if self.attackers else None,
            n=len(self.y), n_attacker=len(self.att), n_test=len(self.test), groups=self.groups,
            discrete=self.discrete))
        res.certificates = self._certificates()
        res.theory = self._theory()
        return res

    def _certificates(self) -> dict:
        """Proposition 2(a) on the test split, for every discrete release: the number of cells,
        the re-identification bound |c|/n and the exact Bayes rate (Appendix I), and the bound
        |c| max_s P(S=s) for every natural target."""
        te = self.test
        out = {}
        for k, v in self.releases.items():
            if not self.discrete[k]:
                continue
            c = v[te]
            out[k] = dict(cells=cells(c), reid_bound=reid_bound(c), reid_bayes_rate=reid_bayes_rate(c),
                          success_bound={t: cell_certificate(c, s[te]) for t, s in self.targets.items()
                                         if "witness" not in t})
        return out

    def _theory(self) -> dict:
        """Table 3 for the label marginal of all records (deterministic labels assumed)."""
        counts = np.bincount(self.y)
        counts = counts[counts > 0]
        if len(counts) < 2:
            return {}
        return collapse_table({"task": counts.tolist()})[0]
