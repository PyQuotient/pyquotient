"""Releases built from a learned quotient, as in the paper's experiments (Appendix F).

Ported from ``run_real_xps.py`` of the supplementary material (functions ``quotient_codes``
and ``derived_codes``, and the posterior release of ``run``), with the same seeds, names and
parameters.

* the posterior itself (for binary Y, the column p(y = 1 | x));
* hard codes that quantise it: quantile bins of p(y = 1 | x) for binary Y (K = 2, 4, 8, 16),
  arg-max and k-means cells of the posterior simplex otherwise (K = m, 2m, 4m), fitted on the
  encoder split;
* target-free codes derived from the finest hard code c: erasure E_p, symmetric noise N_d,
  subpopulation erasure Z_A(f) of the fraction f with the lowest ``hide_score``, and, for
  multiclass Y, merges of predicted classes;
* with a named target, the named-target "funnel" codes, resampled so that the code is
  independent of that target.
"""
from __future__ import annotations

import numpy as np

__all__ = ["posterior_release", "quotient_codes", "derived_codes", "all_releases"]


def posterior_release(post) -> np.ndarray:
    """The posterior release: p(y = 1 | x) for binary decisions, the full vector otherwise."""
    post = np.asarray(post, float)
    return post[:, 1:] if post.shape[1] == 2 else post


def quotient_codes(post, enc, seed=0):
    """Hard codes of the learned quotient: quantised predicted posterior.

    ``post``: (n, m) predicted posteriors; ``enc``: indices of the encoder split, on which the
    bins and the k-means cells are fitted. Returns ``(codes, base)`` where ``base`` is the finest
    code, from which ``derived_codes`` builds the target-free codes."""
    from sklearn.cluster import KMeans
    post = np.asarray(post, float)
    m = post.shape[1]
    codes = {}
    if m == 2:
        for K in (2, 4, 8, 16):
            edges = np.quantile(post[enc, 1], np.linspace(0, 1, K + 1)[1:-1])
            codes[f"quotient_K{K}"] = np.searchsorted(np.unique(edges), post[:, 1], side="right")
        base = codes["quotient_K16"]
    else:
        codes[f"quotient_K{m}"] = post.argmax(1)
        for K in (2 * m, 4 * m):
            km = KMeans(n_clusters=K, n_init=4, random_state=seed).fit(post[enc])
            codes[f"quotient_K{K}"] = km.predict(post)
        base = codes[f"quotient_K{4 * m}"]
    return codes, base


def derived_codes(base, post, hide_score, seed=0, named_target=None):
    """Target-free codes derived from the finest hard code ``base``.

    ``hide_score``: one value per record; Z_A(f) hides the fraction f with the lowest score.
    ``named_target``: optional attribute for the named-target funnel codes. The blank value of
    erasures is K, the number of cells of ``base``."""
    base = np.asarray(base)
    post = np.asarray(post, float)
    hide_score = np.asarray(hide_score, float)
    rng = np.random.default_rng(20_000 + seed)
    K = int(base.max()) + 1
    n = len(base)
    out = {}
    for p in (0.8, 0.6, 0.4, 0.2):
        out[f"erasure_p{p}"] = np.where(rng.random(n) < p, base, K)
    for d in (0.2, 0.4, 0.6, 0.8):
        out[f"noisy_d{d}"] = np.where(rng.random(n) < d, rng.integers(0, K, n), base)
    for f in (0.2, 0.4, 0.6):
        hide = hide_score <= np.quantile(hide_score, f)
        out[f"subpop_f{f}"] = np.where(hide, K, base)
    if named_target is not None:
        S0 = np.asarray(named_target)
        for tag, c in (("funnel_fine", base), ("funnel_label", post.argmax(1) if post.shape[1] > 2 else base)):
            Kc = int(c.max()) + 1
            qbar = np.bincount(c, minlength=Kc) / n
            z = c.copy()
            for s0 in np.unique(S0):
                idx = np.where(S0 == s0)[0]
                qs = np.bincount(c[idx], minlength=Kc) / len(idx)
                keep = np.minimum(1.0, qbar / np.maximum(qs, 1e-12))
                deficit = np.clip(qbar - qs, 0, None)
                move = idx[rng.random(len(idx)) >= keep[c[idx]]]
                if len(move) and deficit.sum() > 0:
                    z[move] = rng.choice(Kc, size=len(move), p=deficit / deficit.sum())
            out[tag] = z
    m = post.shape[1]
    if m > 2:                                    # merge predicted classes with the closest mean posteriors
        lab = post.argmax(1)
        groups = [[k] for k in range(m)]
        cent = [post[lab == k].mean(0) if (lab == k).any() else np.zeros(m) for k in range(m)]
        targets_K = {m - 1, max(2, (m + 1) // 2), 2}
        while len(groups) > 2:
            best = None
            for a in range(len(groups)):
                for b in range(a + 1, len(groups)):
                    ca = np.mean([cent[k] for k in groups[a]], 0)
                    cb = np.mean([cent[k] for k in groups[b]], 0)
                    dist = np.abs(ca - cb).sum()
                    if best is None or dist < best[0]:
                        best = (dist, a, b)
            _, a, b = best
            groups[a] = groups[a] + groups[b]
            groups.pop(b)
            if len(groups) in targets_K:
                mp = np.zeros(m, int)
                for gi, gr in enumerate(groups):
                    mp[gr] = gi
                out[f"merge_K{len(groups)}"] = mp[lab]
    return out


def all_releases(post, enc, hide_score, seed=0, named_target=None):
    """The posterior, the hard codes and the derived codes, with the paper's family labels.
    Returns ``{name: (array, family, discrete)}``."""
    out = {"posterior": (posterior_release(post), "quotient", False)}
    codes, base = quotient_codes(post, enc, seed)
    out.update({k: (v, "quotient", True) for k, v in codes.items()})
    for k, v in derived_codes(base, post, hide_score, seed, named_target).items():
        out[k] = (v, "named" if k.startswith("funnel") else k.split("_")[0], True)
    return out
