"""Quickstart: the paper's pipeline on the scikit-learn digits (no download).

An encoder is trained on half of the images; its last hidden layer is the embedding and its
softmax the posterior. The releases (posterior, hard codes, erasure, noise, subgroup erasure,
merges), the witness targets and the attackers are those of the paper. The image statistics
used as targets below (ink mass, width, centre of mass) follow the spirit of the MNIST
targets of Appendix F; they are an illustration, not the paper's exact definitions. The height is not used: on 8x8
digits it is almost constant.

    python examples/quickstart.py      # about two minutes on a laptop CPU; writes digits_audit.html
"""
import warnings

import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

from pyquotient import Audit, releases, witnesses

warnings.filterwarnings("ignore", message=".*encountered in matmul")   # numpy 2 + Apple Accelerate noise

X, y = load_digits(return_X_y=True)
n = len(y)
perm = np.random.default_rng(0).permutation(n)
enc, att, test = perm[: n // 2], perm[n // 2: 3 * n // 4], perm[3 * n // 4:]

# encoder (MLP 256-128-64, as for the tabular sets) trained on the encoder split only
net = MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=500, random_state=0).fit(X[enc] / 16, y[enc])
h = X / 16
for W, b in zip(net.coefs_[:-1], net.intercepts_[:-1]):
    h = np.maximum(h @ W + b, 0)
embedding, post = h, net.predict_proba(X / 16)

# held-out targets: image statistics in quartiles, and the witnesses of Theorem 2
img = X.reshape(-1, 8, 8)
cols = img.sum(1) > 0
width = cols.shape[1] - np.argmax(cols, 1) - np.argmax(cols[:, ::-1], 1)
mass = img.sum((1, 2))
cx = (img.sum(1) * np.arange(8)).sum(1) / mass
cy = (img.sum(2) * np.arange(8)).sum(1) / mass
hide_score = width + 1e-3 * np.random.default_rng(1).random(n)        # Z_A hides the narrowest digits
targets = {k: witnesses.quantile_bins(v) for k, v in
           dict(ink_q=mass, width_q=hide_score, cx_q=cx, cy_q=cy).items()}
targets.update(witnesses.witness_targets(y, hide_score, X, seed=0))

built = releases.all_releases(post, enc, hide_score, seed=0)
rel = {"plain": embedding, **{k: v for k, (v, _, _) in built.items()}}
families = {"plain": "embed", **{k: fam for k, (_, fam, _) in built.items()}}
groups = dict(embedding=["plain"], posterior=["posterior"], hard_code=[k for k in rel if k.startswith("quotient_K")])

result = Audit(rel, y, targets, att, test, families=families, groups=groups).run()
print(result.summary())
result.to_html("digits_audit.html")
result.to_json("digits_audit.json")
print("\nwrote digits_audit.html and digits_audit.json")
