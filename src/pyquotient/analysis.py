"""Analyses of the paper, ported from the supplementary material with the same definitions.

Sources: ``analyze_real_xps.py`` (pool, price_curve, delta_sweep, witness_table,
subpop_mechanism), ``analyze_attacker_robustness.py`` (attacker configurations, pick_best,
headline comparison, stability, task_table) and ``analyze_downstream.py`` (usefulness for
other tasks).

A *run* is the result of attacking every release once (one seed)::

    dict(seed=0, names=["__Y__", target_1, ...],
         reps=[dict(name, family, discrete, H, attackers={family: dict(CE_val, CE, acc, ece)}), ...])

Per release, utility is u_r = I(Z;Y) / max_r I(Z;Y) and leakage on target t is
l_{r,t} = I(Z;S_t) / H(S_t). Estimates are averaged over seeds by release name. At utility
level tau the feasible set is F_tau = {r : u_r >= tau} and env_t = min_{r in F_tau} l_{r,t}:

* price(tau)   = min_{r in F_tau} max_t (l_{r,t} - env_t), 0 iff one release wins every target;
* winners(tau) = number of distinct releases that are the least leaking on some target;
* share of tau kept by the best single release within delta of env on every target.
"""
from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np

__all__ = ["DELTA", "MARGIN", "TAUS", "CONFIGS", "pick_best", "per_seed", "pool", "price_curve",
           "delta_sweep", "headline", "stability", "task_table", "downstream", "witness_table",
           "subpop_mechanism", "natural_targets", "majority_rates"]

DELTA = 0.01
MARGIN = 0.01
TAUS = np.round(np.arange(0.30, 1.0001, 0.05), 2)
CONFIGS = ("paper", "linear", "mlp_indep", "knn", "gbdt", "best")


# ------------------------------------------------------------------ attacker configurations
def pick_best(atk: dict) -> dict:
    """Per head, the attacker with the lowest validation cross-entropy ("strongest")."""
    n = len(next(iter(atk.values()))["CE"])
    names = list(atk)
    out = dict(CE=[], acc=[], ece=[], who=[])
    for h in range(n):
        vals = [atk[a]["CE_val"][h] for a in names]
        a = names[int(np.nanargmin(vals))]
        for k in ("CE", "acc", "ece"):
            out[k].append(atk[a][k][h])
        out["who"].append(a)
    return out


def _source(rep: dict, config: str) -> dict:
    atk = rep["attackers"]
    if config == "paper":
        return atk["mlp_ref"]
    if config == "best":
        return pick_best(atk)
    return atk["plugin"] if rep["discrete"] else atk[config]


def available_configs(runs) -> list:
    """Configurations computable from the families that were run."""
    out = []
    for c in CONFIGS:
        try:
            for run in runs:
                for r in run["reps"]:
                    _source(r, c)
            out.append(c)
        except KeyError:
            pass
    return out


# ------------------------------------------------------------------ pooling
def per_seed(run: dict, config: str = "paper", clip: bool = True):
    """Utility I(Z;Y) and normalised leakage of every release in one run. The paper's main
    results clip the estimates at zero; Appendix I also reports them raw."""
    out = {}
    for r in run["reps"]:
        H, CE = np.array(r["H"]), np.array(_source(r, config)["CE"])
        I = H - CE
        if clip:
            I = np.clip(I, 0, None)
        out[r["name"]] = dict(family=r["family"], IY=I[0], HY=H[0], leak=I[1:] / np.maximum(H[1:], 1e-9))
    return _names(run)[1:], out


def _names(run):
    """Label names, Y first (stored per run, or per release as in the paper's files)."""
    return run["names"] if "names" in run else run["reps"][0]["names"]


def pool(runs, config: str = "paper", clip: bool = True) -> dict:
    """Average over seeds by release name (Section 5 and Appendix I)."""
    acc = defaultdict(list)
    fam = {}
    tnames = None
    for run in runs:
        tnames, reps = per_seed(run, config, clip)
        for n, r in reps.items():
            acc[n].append(r)
            fam[n] = r["family"]
    names = sorted(acc)
    IY = np.array([np.mean([r["IY"] for r in acc[n]]) for n in names])
    L = np.array([np.mean([r["leak"] for r in acc[n]], 0) for n in names])
    Lsd = np.array([np.std([r["leak"] for r in acc[n]], 0) for n in names])
    return dict(names=names, family=[fam[n] for n in names], u=IY / IY.max(), IY=IY, L=L, Lsd=Lsd,
                targets=list(tnames), n_seeds=len(runs), HY=runs[0]["reps"][0]["H"][0])


def natural_targets(P) -> list:
    """Indices of the targets that are not witnesses."""
    return [i for i, t in enumerate(P["targets"]) if "witness" not in t]


# ------------------------------------------------------------------ below sufficiency
def price_curve(P, cols=None, taus=TAUS, delta=DELTA) -> list:
    """Price / winners / best single release, restricted to the target columns ``cols``."""
    cols = list(range(len(P["targets"]))) if cols is None else cols
    rows = []
    Lc = P["L"][:, cols]
    for tau in taus:
        F = np.where(P["u"] >= tau - 1e-12)[0]
        if len(F) == 0:
            continue
        env = Lc[F].min(0)
        excess = (Lc[F] - env).max(1)
        b = F[np.argmin(excess)]
        winners = {F[np.argmin(Lc[F][:, t])] for t in range(Lc.shape[1])}
        ok = np.all(Lc <= env + delta, axis=1)
        rows.append(dict(tau=float(tau), n_feasible=int(len(F)), price=float(excess.min()),
                         best=P["names"][b], best_family=P["family"][b], n_winners=len(winners),
                         u_star_emp=float(P["u"][ok].max()) if ok.any() else 0.0,
                         noise=float(np.median(P["Lsd"][F][:, cols]))))
    return rows


def delta_sweep(P, tau=0.7, deltas=(0.0, 0.005, 0.01, 0.02, 0.05, 0.1)) -> list:
    """Share of tau kept by the best single release as the tolerance delta grows (all targets)."""
    F = np.where(P["u"] >= tau - 1e-12)[0]
    env = P["L"][F].min(0)
    out = []
    for dl in deltas:
        ok = np.all(P["L"] <= env + dl, axis=1)
        out.append(dict(delta=dl, u_star_over_tau=float(P["u"][ok].max() / tau) if ok.any() else 0.0))
    return out


# ------------------------------------------------------------------ near sufficiency
def headline(P, embedding="plain", posterior="posterior", finest_code=None, margin=MARGIN) -> dict:
    """Posterior and finest hard code against the embedding they are computed from
    (Section 5, Table 4): share of targets not worse (without and with tolerance), largest
    excess, utility kept, mean leakage."""
    ip = P["names"].index(embedding)
    if finest_code is None:
        codes = sorted((n for n in P["names"] if n.startswith("quotient_K")), key=lambda n: int(n.split("K")[1]))
        finest_code = codes[-1] if codes else None
    top = {}
    for key, n in (("posterior", posterior), ("finest_code", finest_code)):
        if n is None or n not in P["names"]:
            continue
        i = P["names"].index(n)
        d = P["L"][i] - P["L"][ip]
        top[key] = dict(release=n, frac_le_0=float(np.mean(d <= 0)), frac_le_001=float(np.mean(d <= margin)),
                        max_excess=float(d.max()), u_kept=float(P["u"][i] / P["u"][ip]),
                        mean_leak=float(P["L"][i].mean()), mean_leak_plain=float(P["L"][ip].mean()))
    return top


def stability(Pa, Pb, keep=None, margin=MARGIN) -> dict:
    """Pairs of releases and targets that configuration a separates by more than ``margin``:
    share on which configuration b agrees, ties (within margin) or reverses the order."""
    La, Lb = Pa["L"], Pb["L"]
    n = len(Pa["names"])
    agree = reverse = tie = 0
    for i, j in itertools.combinations(range(n) if keep is None else keep, 2):
        da, db = La[i] - La[j], Lb[i] - Lb[j]
        s = np.abs(da) > margin
        agree += int(np.sum(s & (np.sign(da) == np.sign(db)) & (np.abs(db) > margin)))
        reverse += int(np.sum(s & (np.sign(da) == -np.sign(db)) & (np.abs(db) > margin)))
        tie += int(np.sum(s & (np.abs(db) <= margin)))
    tot = max(agree + reverse + tie, 1)
    return dict(agree=agree / tot, tie=tie / tot, reverse=reverse / tot, n=tot)


# ------------------------------------------------------------------ matched utility
def task_table(runs, groups: dict, embedding="plain") -> dict:
    """Accuracy, log-loss and ECE of the decision head (attacker chosen per release on
    validation), and the release of each group closest to the embedding in accuracy
    (Table 6) or log-loss (Table 10), with its mean leakage on natural targets."""
    rows = {}
    for run in runs:
        for r in run["reps"]:
            s = pick_best(r["attackers"])
            rows.setdefault(r["name"], dict(family=r["family"], acc=[], ce=[], ece=[]))
            rows[r["name"]]["acc"].append(s["acc"][0])
            rows[r["name"]]["ce"].append(s["CE"][0])
            rows[r["name"]]["ece"].append(s["ece"][0])
    P = pool(runs, "best", False)
    nat = natural_targets(P)
    for n, v in rows.items():
        v.update(acc=float(np.mean(v["acc"])), ce=float(np.mean(v["ce"])), ece=float(np.mean(v["ece"])),
                 mean_leak_nat=float(P["L"][P["names"].index(n), nat].mean()))
    ref = rows[embedding]
    matched = {}
    for crit in ("acc", "ce"):
        matched[crit] = {}
        for g, ns in groups.items():
            ns = [n for n in ns if n in rows]
            if ns:
                b = min(ns, key=lambda n: abs(rows[n][crit] - ref[crit]))
                matched[crit][g] = dict(release=b, **{k: rows[b][k] for k in ("acc", "ce", "ece", "mean_leak_nat")})
    return dict(rows=rows, matched=matched)


# ------------------------------------------------------------------ other tasks
def majority_rates(labels: dict, test) -> dict:
    """Majority-class accuracy of every task on the test split (run_task_baselines.py)."""
    test = np.asarray(test)
    return {k: float(np.bincount(np.asarray(v)[test]).max() / len(test)) for k, v in labels.items()}


def _best_head(rep):
    atk = rep["attackers"]
    names = list(atk)
    acc, ce = [], []
    for h in range(len(rep["H"])):
        a = names[int(np.nanargmin([atk[n]["CE_val"][h] for n in names]))]
        acc.append(atk[a]["acc"][h])
        ce.append(atk[a]["CE"][h])
    return np.array(acc)


def downstream(runs, majority: dict, picks: dict) -> dict:
    """Usefulness for other tasks (Table 7): mean accuracy on natural targets of each picked
    release, and the share of the embedding's gain over the majority class that it keeps,
    over the tasks on which the embedding exceeds the majority rate by at least 0.5 point.
    ``picks``: e.g. ``dict(plain="plain", posterior="posterior", code="quotient_K40")``;
    the key ``plain`` is the embedding."""
    rows = {k: [] for k in picks}
    names = _names(runs[0])
    nat = [i for i, n in enumerate(names) if n != "__Y__" and "witness" not in n]
    for run in runs:
        R = {r["name"]: r for r in run["reps"]}
        for k, n in picks.items():
            rows[k].append(_best_head(R[n])[nat])
    maj = np.array([majority[names[i]] for i in nat])
    A = {k: np.mean(v, 0) for k, v in rows.items()}
    gain = A["plain"] - maj
    useful = gain > 0.005
    out = dict(n_tasks=len(nat), n_tasks_embedding_above_majority=int(useful.sum()), majority=float(maj.mean()),
               **{f"acc_{k}": float(A[k].mean()) for k in A})
    for k in picks:
        if k != "plain":
            out[f"share_gain_kept_{k}"] = (float((A[k][useful] - maj[useful]).sum() / gain[useful].sum())
                                           if useful.any() else None)
    return out


# ------------------------------------------------------------------ witnesses
def witness_table(P) -> dict:
    """For each witness target: leakage of the Z_A code that hides that subgroup against the
    other releases of at least its utility minus 0.05."""
    out = {}
    for t, name in enumerate(P["targets"]):
        if not name.startswith("witness"):
            continue
        f = name.split("_f")[1]
        if f"subpop_f{f}" not in P["names"]:
            continue
        i = P["names"].index(f"subpop_f{f}")
        others = [j for j in range(len(P["names"])) if j != i and P["u"][j] >= P["u"][i] - 0.05]
        out[name] = dict(zA_leak=float(P["L"][i, t]), zA_u=float(P["u"][i]),
                         min_other_leak=float(min(P["L"][j, t] for j in others)) if others else None,
                         n_other_equal_or_higher_u=len(others))
    return out


def subpop_mechanism(P, hide_attribute: str) -> dict:
    """Z_A(f): leakage on its own witness against the best other feasible release, and on the
    attribute that defines its hidden subgroup against the worst other one."""
    ta = P["targets"].index(hide_attribute)
    out = {}
    for f in ("0.2", "0.4", "0.6"):
        if f"subpop_f{f}" not in P["names"] or f"witness_f{f}" not in P["targets"]:
            continue
        i = P["names"].index(f"subpop_f{f}")
        tw = P["targets"].index(f"witness_f{f}")
        F = [j for j in range(len(P["names"])) if j != i and P["u"][j] >= P["u"][i]]
        dtw = P["targets"].index(f"dwitness_f{f}") if f"dwitness_f{f}" in P["targets"] else None
        out[f] = dict(u=float(P["u"][i]), witness_leak=float(P["L"][i, tw]),
                      dwitness_leak=float(P["L"][i, dtw]) if dtw is not None else None,
                      dwitness_best_other=float(min(P["L"][j, dtw] for j in F)) if (dtw is not None and F) else None,
                      witness_best_other=float(min(P["L"][j, tw] for j in F)) if F else None,
                      attr=hide_attribute, attr_leak=float(P["L"][i, ta]),
                      attr_max_other=float(max(P["L"][j, ta] for j in F)) if F else None, n_other=len(F))
    return out
