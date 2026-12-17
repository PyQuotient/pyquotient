# Quickstart

The example below runs the paper's pipeline on the scikit-learn digits (no download, about a
minute on a laptop CPU). The full script is `examples/quickstart.py`.

## 1. Split the records

As in the paper: an **encoder** split to train the model, an **attacker** split to train the
attackers, and a **test** split to measure.

```python
import numpy as np
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
perm = np.random.default_rng(0).permutation(len(y))
enc, att, test = np.split(perm, [len(y) // 2, 3 * len(y) // 4])
```

## 2. Train a model: its embedding and its posterior

```python
from sklearn.neural_network import MLPClassifier

net = MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=500, random_state=0).fit(X[enc] / 16, y[enc])
h = X / 16
for W, b in zip(net.coefs_[:-1], net.intercepts_[:-1]):
    h = np.maximum(h @ W + b, 0)
embedding, post = h, net.predict_proba(X / 16)
```

## 3. Build the candidate releases

`all_releases` builds the paper's pool from the posterior: the posterior itself, hard codes,
erasure $E_p$, noise $N_d$, subgroup erasure $Z_A(f)$ and merges of predicted classes.
`hide_score` defines the subgroup that $Z_A$ hides (its lowest fraction $f$).

```python
from pyquotient import releases

hide_score = ...                       # e.g. the width of each digit
built = releases.all_releases(post, enc, hide_score, seed=0)
rel = {"plain": embedding, **{k: v for k, (v, _, _) in built.items()}}
```

## 4. Choose held-out attributes

Attributes the model never saw. `quantile_bins` gives quartile attributes;
`witness_targets` adds the witnesses of Theorem 2 (the decision on the hidden subgroup, a
decoy elsewhere).

```python
from pyquotient import witnesses

targets = {"ink_q": witnesses.quantile_bins(X.sum(1))}
targets.update(witnesses.witness_targets(y, hide_score, X, seed=0))
```

## 5. Run the audit

```python
from pyquotient import Audit

result = Audit(rel, y, targets, att, test).run()
print(result.summary())
result.to_html("audit.html")
```

`Audit` attacks every release with every attacker family of the paper and gathers the
paper's analyses. See [Reading the report](report.md).

!!! tip "Faster runs"
    `Audit(..., attackers=("mlp_ref", "plugin"))` uses only the paper's main attacker (and the
    contingency table on codes), as in Section 5 of the paper.
