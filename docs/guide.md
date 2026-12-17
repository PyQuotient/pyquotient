# Audit your own model

## What you need

| Input | Description |
|---|---|
| `releases` | `{name: array}`, one row per record. Integer 1-D arrays are treated as discrete codes, other arrays as continuous releases. |
| `y` | the decision labels |
| `targets` | `{name: integer array}`: held-out attributes the model was not trained on |
| `att`, `test` | indices of the attacker split and of the test split; keep the records used to train the model out of both |
| `embedding`, `posterior` | names of the embedding and of the posterior computed from it (default `"plain"` and `"posterior"`) |

## Typical pipeline

1. Train your model on an encoder split.
2. Take its embedding and its predicted posterior on every record.
3. Build the candidate releases with `releases.all_releases(post, enc, hide_score)`, or pass
   your own (other defences, other layers, ...).
4. Choose attributes: columns of your data (`witnesses.quantile_bins` for numbers), and
   `witnesses.witness_targets` if you include subgroup erasures.
5. `Audit(releases, y, targets, att, test).run()`.

```python
from pyquotient import Audit

result = Audit(
    releases={"plain": emb, "posterior": post[:, 1:], "my_defence": z_def, "label": post.argmax(1)},
    y=y, targets={"age_q": age_q, "sex": sex}, att=att_idx, test=test_idx,
    families={"my_defence": "defence"},
    groups={"embedding": ["plain"], "posterior": ["posterior"], "defence": ["my_defence"]},
    seeds=(0, 1, 2),
).run(verbose=True)
```

## Options

* `attackers` — subset of `("mlp_ref", "linear", "mlp_indep", "knn", "gbdt", "plugin")`.
  Default: all. `("mlp_ref", "plugin")` is the paper's main setting and is much faster.
* `seeds` — the attackers are re-trained and their validation part re-drawn for each seed;
  estimates are averaged over seeds by release name.
* `discrete={"name": True}` — force a release to be treated as a code.
* `families` — labels shown in the report (default: the name before the first underscore).
* `groups` — enables the matched-performance tables.

## Good practice

* Attackers only give lower bounds. Read the section on attacker dependence before drawing
  conclusions from small differences.
* Keep the attacker and test splits large enough; small splits make estimates noisy, as on the
  two citation graphs of the paper.
* A target that is constant on the test split is refused: its normalised leakage is undefined.

## Working with the analyses directly

Every section of the report is a method of `AuditResult`:

```python
result.headline("best", clip=False)   # posterior and finest code against the embedding
result.price_curve()                  # below-sufficiency statistics per tau
result.delta_sweep(tau=0.7)
result.stability()                    # ordering across attacker families
result.task_table(groups)             # matched accuracy and log-loss
result.pool("paper", clip=True)       # utilities and leakage matrix
```

The functions themselves are in `pyquotient.analysis` and accept runs saved in the paper's
format.
