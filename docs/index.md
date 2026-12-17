# pyquotient

**Audit what a released representation reveals, with the methods of
*Universal Privacy Is All-or-Nothing: A Phase Transition at Decision Sufficiency*.**

Machine-learning systems release embeddings, scores and predictions without knowing which
attribute an adversary will try to infer: age, a word of a document, or the identity of the
record itself. Can one release be at least as private as every equally useful alternative, for
**every** attribute and **every** attacker?

The paper proves that the answer is all or nothing.

![The phase transition in one picture](assets/concept.png)

* **(a) At sufficiency, one safest release.** If the release keeps everything the task needs,
  the safest choice is unique: merge the inputs that deserve the same answer. This is the
  **quotient**: it reveals which answer an input deserves, and nothing more.
* **(b) Below sufficiency, no universal winner.** As soon as task information is traded away,
  equally useful releases protect different people (here, hiding answers at random or hiding
  a subgroup), and none is safest on every attribute.

`pyquotient` turns this into tools you can run on your own model:

<div class="grid cards" markdown>

- **Audit releases** — attack every candidate release (embedding, posterior, hard codes, ...)
  with the paper's six attacker families, on held-out attributes, and get the paper's analyses
  in one report. → [Quickstart](quickstart.md)
- **Certify hard codes** — bounds that hold for every attacker and every attribute, read off
  the number of cells, with no estimator. → [Exact tools](theory.md)
- **Compare releases exactly** — on finite tasks, decide whether one release is safer than
  another for every attribute (Blackwell), and compute the price of universality.
  → [Exact tools](theory.md)
- **Reproduce the paper** — the code is ported from the paper's scripts, and the test suite
  checks that it gives the same numbers. → [Fidelity](reproducibility.md)

</div>

```bash
pip install pyquotient
```
