"""Parity with the paper: the ported analyses, applied to the saved attacker results of the
paper, must give the published summaries. Skipped when the saved results are not available
(set PYQUOTIENT_PAPER_RESULTS to the folder that holds attacker_robustness/)."""
import json
import os

import numpy as np
import pytest

from pyquotient import analysis as A

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("PYQUOTIENT_PAPER_RESULTS",
                     os.path.join(HERE, "..", "..", "Rebuttal ICLR 2027", "resultats"))
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(RES, "attacker_robustness")),
                                reason="saved results of the paper not available")
DATASETS = ["adult", "bank", "cora", "citeseer", "pubmed", "mnist", "fashion", "cifar10", "sst2"]


def runs_of(d):
    folder = os.path.join(RES, "attacker_robustness")
    return [json.load(open(os.path.join(folder, f))) for f in sorted(os.listdir(folder))
            if f.startswith(f"{d}_s") and f.endswith(".json")]


@pytest.fixture(scope="module")
def summary():
    return json.load(open(os.path.join(RES, "attacker_robustness_summary.json")))["by_dataset"]


def close(a, b):
    if isinstance(a, dict):
        assert set(b) <= set(a) or set(a) <= set(b)
        for k in set(a) & set(b):
            close(a[k], b[k])
    elif isinstance(a, (float, int)) and not isinstance(a, bool):
        assert a == pytest.approx(b, abs=1e-12), (a, b)
    else:
        assert a == b


@pytest.mark.parametrize("d", DATASETS)
def test_headline_and_below_sufficiency(d, summary):
    runs = runs_of(d)
    for c in A.CONFIGS:
        for clip, key in ((True, "clipped"), (False, "raw")):
            P = A.pool(runs, c, clip)
            ref = summary[d]["configs"][c][key]
            mine = A.headline(P)
            close({k: {kk: vv for kk, vv in v.items() if kk != "release"} for k, v in mine.items()}, ref["top"])
            curve = {round(r["tau"], 2): r for r in A.price_curve(P)}
            win = [r["n_winners"] for t, r in curve.items() if t <= 0.7]
            assert curve[0.7]["n_winners"] == ref["winners_tau07"]
            assert min(win) == ref["winners_min"] and max(win) == ref["winners_max"]
            assert curve[0.7]["price"] == pytest.approx(ref["price_tau07"], abs=1e-12)
            sweep = {x["delta"]: x["u_star_over_tau"] for x in A.delta_sweep(P)}
            assert sweep[0.0] == pytest.approx(ref["u_star_delta0"], abs=1e-12)
            assert sweep[0.01] == pytest.approx(ref["u_star_delta001"], abs=1e-12)


@pytest.mark.parametrize("d", DATASETS)
def test_stability(d, summary):
    runs = runs_of(d)
    Pp = A.pool(runs, "paper", False)
    for c in A.CONFIGS:
        if c != "paper":
            close(A.stability(Pp, A.pool(runs, c, False)), summary[d]["stability_vs_paper"][c])


@pytest.mark.parametrize("d", DATASETS)
def test_matched_task_table(d, summary):
    runs = runs_of(d)
    names = [r["name"] for r in runs[0]["reps"]]
    groups = dict(embedding=["plain"], posterior=["posterior"], leace=["leace"],
                  vib=[n for n in names if n.startswith("vib")], censoring=[n for n in names if n.startswith("adv")],
                  hard_code=[n for n in names if n.startswith("quotient_K")])
    close(A.task_table(runs, groups)["matched"], summary[d]["task"]["matched"])


@pytest.mark.parametrize("d", DATASETS)
def test_downstream(d):
    ref = json.load(open(os.path.join(RES, "downstream_summary.json")))[d]
    base = json.load(open(os.path.join(RES, "task_baselines.json")))
    runs = runs_of(d)[:3]
    codes = sorted((r["name"] for r in runs[0]["reps"] if r["name"].startswith("quotient_K")),
                   key=lambda n: int(n.split("K")[1]))
    picks = dict(plain="plain", posterior="posterior", code=codes[-1], label=codes[0])
    names = runs[0]["reps"][0]["names"]
    # the paper averages the majority rates of the three seeds
    maj = {n: float(np.mean([base[f"{d}_s{s}"][n] for s in (0, 1, 2)])) for n in names if n != "__Y__" and "witness" not in n}
    out = A.downstream(runs, maj, picks)
    for k in ("n_tasks", "n_tasks_embedding_above_majority", "majority", "acc_plain", "acc_posterior", "acc_code",
              "acc_label", "share_gain_kept_posterior", "share_gain_kept_code", "share_gain_kept_label"):
        if ref[k] is None:
            assert out[k] is None
        else:
            assert out[k] == pytest.approx(ref[k], abs=1e-9), k
