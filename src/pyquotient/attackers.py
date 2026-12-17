"""Attackers and leakage estimates of the paper (Appendix F and Appendix I).

Ported from ``run_attacker_robustness.py`` of the supplementary material, with the same
architectures, optimisers, seeds, grids and splits. For a release R and a list of labels
(the decision Y first, then the targets), every attacker family is trained on the attacker
split, its epoch or hyper-parameters are chosen on a 15 % validation part of that split, and
the test cross-entropy CE gives the variational estimates

    I(Z;Y) ~ H(Y) - CE_Y,      I(Z;S_t) ~ H(S_t) - CE_t      (nats, H on the test split).

Continuous releases are standardised; discrete codes are one-hot.

Families
--------
continuous releases
    ``mlp_ref``    the paper's attacker: one multi-head MLP 256-256 (AdamW, lr 1e-3)
    ``linear``     multi-head linear probe (AdamW, lr 3e-3)
    ``mlp_indep``  one independent MLP 512-512-512 per target, dropout 0.1
    ``knn``        k-nearest neighbours, k and smoothing chosen on validation
    ``gbdt``       gradient-boosted trees, one model per target
discrete codes
    ``mlp_ref``    the paper's attacker
    ``plugin``     contingency table with shrinkage to the marginal, chosen on validation
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

__all__ = ["CONTINUOUS", "DISCRETE", "attack", "prepare"]

CONTINUOUS = ("mlp_ref", "linear", "mlp_indep", "knn", "gbdt")
DISCRETE = ("mlp_ref", "plugin")
BS = 256
K_GRID = (5, 10, 20, 50, 100, 200, 300)
LAM_GRID = (0.1, 1.0, 5.0, 20.0)


def _torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as e:  # pragma: no cover
        raise ImportError("the attackers need PyTorch: pip install torch") from e
    return torch, nn, F


def _device():
    torch, _, _ = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def metrics(logp, y, n_bins=15):
    """Cross-entropy, accuracy and expected calibration error from log-probabilities."""
    torch, _, F = _torch()
    ce = F.nll_loss(logp, y).item()
    conf, pred = logp.exp().max(1)
    correct = (pred == y).float()
    acc = correct.mean().item()
    edges = torch.linspace(0, 1, n_bins + 1, device=logp.device)[1:-1]
    idx = torch.bucketize(conf, edges, right=True)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.float().mean().item() * abs(correct[m].mean().item() - conf[m].mean().item())
    return ce, acc, ece


def _empty(n):
    return dict(CE_val=[float("nan")] * n, CE=[float("nan")] * n, acc=[float("nan")] * n, ece=[float("nan")] * n)


def _store(rec, h, ce_val, m):
    rec["CE_val"][h], rec["CE"][h], rec["acc"][h], rec["ece"][h] = float(ce_val), m[0], m[1], m[2]


def prepare(R, labels, att, test, seed, discrete):
    """Features and splits: ``att`` is the attacker split (85 % train, 15 % validation, drawn
    with the seed), ``test`` the test split. ``labels``: list of integer arrays, Y first."""
    torch, _, _ = _torch()
    dev = _device()
    R = np.asarray(R)
    att, test = np.asarray(att), np.asarray(test)
    rng = np.random.default_rng(50_000 + seed)
    labs = [np.asarray(l).astype(np.int64) for l in labels]
    ncls = [int(l.max()) + 1 for l in labs]
    if discrete:
        Xr = np.eye(int(R.max()) + 1, dtype=np.float32)[R.astype(int)]
    else:
        R = R.reshape(len(R), -1)
        mu, sd = R[att].mean(0), R[att].std(0) + 1e-6
        Xr = ((R - mu) / sd).astype(np.float32)
    a = rng.permutation(att)
    tr, va = a[: int(0.85 * len(a))], a[int(0.85 * len(a)):]
    H = []
    for l in labs:
        p = np.bincount(l[test], minlength=int(l.max()) + 1) / len(test)
        p = p[p > 0]
        H.append(float(-(p * np.log(p)).sum()))
    return SimpleNamespace(labs=labs, ncls=ncls, splits=np.cumsum([0] + ncls), Xnp=Xr, H=H,
                           X=torch.tensor(Xr, device=dev), L=torch.tensor(np.stack(labs, 1), device=dev),
                           tr=torch.tensor(tr, device=dev), va=torch.tensor(va, device=dev),
                           te=torch.tensor(test, device=dev), tr_np=tr, va_np=va, te_np=test,
                           epochs=60 if len(tr) > 3000 else 150, dev=dev)


def _train_multihead(net, opt, P):
    """The epoch is selected per head on validation."""
    torch, _, F = _torch()
    n = len(P.ncls)
    best_va = np.full(n, np.inf)
    rec = _empty(n)

    def ce_of(out, idx):
        return torch.stack([F.cross_entropy(out[:, P.splits[i]:P.splits[i + 1]], P.L[idx, i]) for i in range(n)])

    for _ in range(P.epochs):
        net.train()
        perm = P.tr[torch.randperm(len(P.tr), device=P.dev)]
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            opt.zero_grad()
            ce_of(net(P.X[b]), b).sum().backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = ce_of(net(P.X[P.va]), P.va).cpu().numpy()
            ot = net(P.X[P.te])
            for h in np.where(v < best_va)[0]:
                best_va[h] = v[h]
                logp = F.log_softmax(ot[:, P.splits[h]:P.splits[h + 1]], 1)
                _store(rec, int(h), v[h], metrics(logp, P.L[P.te, int(h)]))
    return rec


def mlp_ref(P, seed):
    torch, nn, _ = _torch()
    torch.manual_seed(50_000 + seed)
    net = nn.Sequential(nn.Linear(P.X.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                        nn.Linear(256, int(sum(P.ncls)))).to(P.dev)
    return _train_multihead(net, torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4), P)


def linear_probe(P, seed):
    torch, nn, _ = _torch()
    torch.manual_seed(60_000 + seed)
    net = nn.Linear(P.X.shape[1], int(sum(P.ncls))).to(P.dev)
    return _train_multihead(net, torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4), P)


def mlp_indep(P, seed):
    torch, nn, _ = _torch()

    class IndependentMLPs(nn.Module):
        def __init__(self, d, ncls, w=512, p=0.1):
            super().__init__()
            self.nets = nn.ModuleList([nn.Sequential(nn.Linear(d, w), nn.ReLU(), nn.Dropout(p), nn.Linear(w, w), nn.ReLU(),
                                                     nn.Dropout(p), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, k))
                                       for k in ncls])

        def forward(self, x):
            return torch.cat([n(x) for n in self.nets], 1)

    torch.manual_seed(70_000 + seed)
    net = IndependentMLPs(P.X.shape[1], P.ncls).to(P.dev)
    return _train_multihead(net, torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4), P)


def knn(P):
    torch, _, F = _torch()
    n = len(P.ncls)
    rec = _empty(n)
    kmax = min(max(K_GRID), len(P.tr))
    Xtr = P.X[P.tr]

    def neighbours(q):
        out = []
        for i in range(0, len(q), 2048):
            out.append(torch.cdist(P.X[q[i:i + 2048]], Xtr).topk(kmax, largest=False).indices)
        return torch.cat(out)

    nv, nt = neighbours(P.va), neighbours(P.te)
    for h, K in enumerate(P.ncls):
        ytr, yva, yte = P.L[P.tr, h], P.L[P.va, h], P.L[P.te, h]
        prior = (torch.bincount(ytr, minlength=K).float() + 1e-3) / (len(ytr) + 1e-3 * K)
        best = (float("inf"), None, None)
        for k in (k for k in K_GRID if k <= kmax):
            c = F.one_hot(ytr[nv[:, :k]], K).sum(1).float()
            for lam in LAM_GRID:
                v = F.nll_loss(((c + lam * prior) / (k + lam)).log(), yva).item()
                if v < best[0]:
                    best = (v, k, lam)
        v, k, lam = best
        c = F.one_hot(ytr[nt[:, :k]], K).sum(1).float()
        _store(rec, h, v, metrics(((c + lam * prior) / (k + lam)).log(), yte))
    return rec


def gbdt(P, seed):
    torch, _, F = _torch()
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    n = len(P.ncls)
    rec = _empty(n)
    Xtr, Xva, Xte = P.Xnp[P.tr_np], P.Xnp[P.va_np], P.Xnp[P.te_np]

    def full(clf, X, K):
        p = np.full((len(X), K), 1e-6)
        p[:, clf.classes_] = np.maximum(clf.predict_proba(X), 1e-6)   # no zero probability
        return torch.tensor(np.log(p / p.sum(1, keepdims=True)), dtype=torch.float32, device=P.dev)

    for h, K in enumerate(P.ncls):
        ytr, yva, yte = P.labs[h][P.tr_np], P.L[P.va, h], P.L[P.te, h]
        if len(np.unique(ytr)) < 2:                 # one class in the attacker split: predict it
            prior = (np.bincount(ytr, minlength=K) + 1e-3) / (len(ytr) + 1e-3 * K)
            lp = torch.tensor(np.log(prior), dtype=torch.float32, device=P.dev)
            _store(rec, h, F.nll_loss(lp.expand(len(yva), -1), yva).item(), metrics(lp.expand(len(yte), -1), yte))
            continue
        kw = dict(learning_rate=0.1, max_leaf_nodes=15, random_state=50_000 + seed)
        try:
            clf = HGB(max_iter=150, early_stopping=True, validation_fraction=0.15, n_iter_no_change=10, **kw).fit(Xtr, ytr)
        except ValueError:                          # a class too rare for the internal stratified split
            clf = HGB(max_iter=50, early_stopping=False, **kw).fit(Xtr, ytr)
        _store(rec, h, F.nll_loss(full(clf, Xva, K), yva).item(), metrics(full(clf, Xte, K), yte))
    return rec


def plugin(P, R):
    torch, _, _ = _torch()
    R = np.asarray(R).astype(int)
    n = len(P.ncls)
    rec = _empty(n)
    nc = int(R.max()) + 1
    for h, K in enumerate(P.ncls):
        y = P.labs[h]
        T = np.zeros((nc, K))
        np.add.at(T, (R[P.tr_np], y[P.tr_np]), 1)
        prior = (T.sum(0) + 1e-3) / (T.sum() + 1e-3 * K)
        rows = T.sum(1, keepdims=True)
        best = (float("inf"), None)
        for lam in LAM_GRID:
            p = (T + lam * prior) / (rows + lam)
            v = float(-np.log(p[R[P.va_np], y[P.va_np]]).mean())
            if v < best[0]:
                best = (v, p)
        logp = torch.tensor(np.log(best[1][R[P.te_np]]), dtype=torch.float32, device=P.dev)
        _store(rec, h, best[0], metrics(logp, P.L[P.te, h]))
    return rec


def attack(R, labels, att, test, seed=0, discrete=False, families=None) -> dict:
    """Attack one release with every family of the paper (or the subset ``families``).

    Returns ``dict(H, discrete, n_test, attackers={family: dict(CE_val, CE, acc, ece)},
    seconds)``, one entry per label in every list (Y first)."""
    allowed = DISCRETE if discrete else CONTINUOUS
    fams = allowed if families is None else tuple(f for f in families if f in allowed)
    if not fams:
        raise ValueError(f"no family of {families} applies to a {'discrete' if discrete else 'continuous'} release; "
                         f"choose among {allowed}")
    P = prepare(R, labels, att, test, seed, discrete)
    fns = dict(mlp_ref=lambda: mlp_ref(P, seed), plugin=lambda: plugin(P, R), linear=lambda: linear_probe(P, seed),
               mlp_indep=lambda: mlp_indep(P, seed), knn=lambda: knn(P), gbdt=lambda: gbdt(P, seed))
    res, t = {}, {}
    for f in fams:
        t0 = time.time()
        res[f] = fns[f]()
        t[f] = round(time.time() - t0, 2)
    return dict(H=P.H, discrete=bool(discrete), n_test=int(len(P.te_np)), attackers=res, seconds=t)
