<h1 align="center">pyquotient</h1>

<p align="center">
<b>Audit what a released representation reveals — with the methods of<br>
<i>Universal Privacy Is All-or-Nothing: A Phase Transition at Decision Sufficiency</i>.</b>
</p>

<p align="center">
<a href="https://pyquotient.github.io/pyquotient/">Documentation</a> ·
<a href="https://pyquotient.github.io/pyquotient/quickstart/">Quickstart</a> ·
<a href="https://pyquotient.github.io/pyquotient/concepts/">The idea in five minutes</a> ·
<a href="#citation">Citation</a>
</p>

<p align="center">
<a href="https://github.com/PyQuotient/pyquotient/actions/workflows/tests.yml"><img src="https://github.com/PyQuotient/pyquotient/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
<a href="https://github.com/PyQuotient/pyquotient/actions/workflows/docs.yml"><img src="https://github.com/PyQuotient/pyquotient/actions/workflows/docs.yml/badge.svg" alt="docs"></a>
<a href="https://pypi.org/project/pyquotient/"><img src="https://img.shields.io/pypi/v/pyquotient" alt="PyPI"></a>
<a href="https://github.com/PyQuotient/pyquotient/actions/workflows/tests.yml"><img src="https://img.shields.io/badge/tested%20on-python%203.10%20%7C%203.12%20%7C%203.13-blue" alt="Tested on Python 3.10, 3.12, 3.13"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
<!-- Zenodo DOI badge: once Zenodo has archived the first release, replace ZENODO_ID by the concept record
     number (zenodo.org/records/<number>) and uncomment.
<a href="https://doi.org/10.5281/zenodo.ZENODO_ID"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.ZENODO_ID.svg" alt="DOI"></a>
-->
</p>

---

Models release embeddings, scores and predictions without knowing which attribute an
adversary will try to infer. Can one release be at least as private as every equally useful
alternative, **for every attribute and every attacker**? The answer is all or nothing:

![The phase transition in one picture](https://raw.githubusercontent.com/PyQuotient/pyquotient/main/docs/assets/concept.png)

* **At sufficiency, one safest release.** Keep everything the task needs and merge the inputs
  that deserve the same answer: the **quotient** reveals which answer an input deserves, and
  nothing more.
* **Below sufficiency, no universal winner.** Equally useful releases protect different
  people, and none is safest on every attribute.

`pyquotient` lets you check this on your own model.

## Install

```bash
pip install pyquotient
```

## Audit a model in a few lines

```python
from pyquotient import Audit, releases, witnesses

# your model: an embedding and a predicted posterior for every record,
# trained on the `enc` split; `att` and `test` are held out
built = releases.all_releases(post, enc, hide_score)   # posterior, hard codes, E, N, Z_A, merges
rel = {"plain": embedding, **{k: v for k, (v, _, _) in built.items()}}

targets = {"age_q": witnesses.quantile_bins(age), "sex": sex}     # attributes nobody trained on
targets.update(witnesses.witness_targets(y, hide_score, X))       # witnesses of Theorem 2

result = Audit(rel, y, targets, att, test).run()
print(result.summary())
result.to_html("audit.html")
```

The report answers, with the paper's analyses:

| Question | Section of the report |
|---|---|
| How useful is each release, and how much does it leak? | Releases |
| Does the posterior leak less than the embedding on every attribute? | Near sufficiency |
| Below sufficiency, is any release safest everywhere? | Below sufficiency |
| Would another attacker change the ranking? | Does the ordering depend on the attacker? |
| At equal accuracy, which release leaks least? | At matched task performance |
| What can *any* attacker learn from a hard code? | Certificates |
| What does universal safety cost for this task? | Price of universality |

A complete, runnable example: [`examples/quickstart.py`](examples/quickstart.py) (scikit-learn
digits, no download).

## Without any attacker

```python
from pyquotient import certificates as C, price

C.reid_bound(codes)            # re-identification by any attacker <= |c| / n   (Proposition 2)
C.cell_certificate(codes, sex) # success on `sex` <= |c| max_s P(s)            (Proposition 2)
price.collapse_table({"Cora": [351, 217, 418, 818, 426, 298, 180]})   # Table 3
```

On finite tasks, `DiscreteTask` decides exactly whether one release is safer than another for
every attribute (Blackwell) and computes Le Cam deficiencies.

## Command line

```bash
pyquotient audit data.npz --y y --release plain --release posterior --target age_q --att att --test test --html audit.html
pyquotient certify data.npz --codes quotient_K4 --target sex
pyquotient price --counts 29780,37569 --eps 0.01
```

## Faithful to the paper

The attackers, releases, witnesses and analyses are ported from the paper's scripts with the
same seeds and settings. When the paper's code and saved results are available, the test suite
runs that code side by side and recovers the published numbers to 1e-12
([details](https://pyquotient.github.io/pyquotient/reproducibility/)).

## Citation

```bibtex
@inproceedings{diop2027universal,
  title     = {Universal Privacy Is All-or-Nothing: A Phase Transition at Decision Sufficiency},
  author    = {Diop, Lamine and Kamhoua, Charles A.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgments

This work was jointly supported by the French National Research Agency (ANR) through the projects
"PANDORA" (ANR-24-CE23-0950) and "DECIDON" (ANR-25-CE38-4063). Research was sponsored by the DEVCOM
Army Research Laboratory and was accomplished under Grant Number W911NF-24-1-0250. The views and
conclusions contained in this document are those of the authors and should not be interpreted as
representing the official policies, either expressed or implied, of the DEVCOM Army Research Laboratory
or the U.S. Government. The U.S. Government is authorized to reproduce and distribute reprints for
Government purposes notwithstanding any copyright notation herein.

## License

MIT
