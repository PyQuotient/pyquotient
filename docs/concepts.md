# The idea in five minutes

## Releases, attributes, attackers

* An **input** $X$: a record, a node, an image, a sentence.
* A **decision** $Y$ the task needs, e.g. a label.
* A **release** $Z$ computed from $X$: an embedding, a predicted posterior, a label, a noisy
  code. Its **utility** is the information it carries about the decision, $I(Z;Y)$. The
  largest possible utility is $I = I(X;Y)$; a release that reaches it is **sufficient**.
* An **attribute** $S$ is anything computed from the input: a demographic field, a word, or the
  identity of the record. An **attacker** sees $Z$ and guesses $S$.

## Safer for everyone means "can be simulated"

A release $Z^\star$ is at least as private as $Z$ for every attribute and every attacker
exactly when $Z^\star$ can be obtained by post-processing $Z$ (Blackwell's theorem,
Proposition 1 of the paper). Comparing releases through one leakage measure, such as mutual
information on one attribute, is strictly weaker.

## The quotient

Two inputs are *decision-equivalent* if they induce the same distribution of the decision. The
**quotient** maps each input to its equivalence class: it keeps exactly what the task needs and
nothing more. With deterministic labels, the quotient is simply the label. In practice it is
**learned**: the predicted posterior, or a hard code that quantises it.

## All or nothing

| Utility level | What the paper proves |
|---|---|
| full ($\tau = I$) | the quotient is the safest release, for every attribute and every attacker (Theorem 1a) |
| strictly between 0 and $I$ | no release is safest: two simple releases of equal utility, erasure $E$ and noise $N$, already rule it out (Theorem 1b) |
| below $I$, rich inputs | the best universally safe utility is $0$: the price is total (Theorem 2) |
| tolerating leakage $\varepsilon$ | utility is bought only in proportion to $\varepsilon$ (Theorem 3) |

![Price of universality](assets/price.png){ width="520" }

## What this means for a release

* If the recipient needs the decision, release the **learned quotient**. It inherits the
  universal guarantee up to its own error rate (Proposition 3).
* Prefer **hard codes** (a few cells): their guarantee needs no estimator. With $|c|$ cells, any
  attacker of any attribute succeeds with probability at most $|c|$ times the most likely
  value, and re-identifies one of $n$ records with probability at most $|c|/n$
  (Proposition 2).
* An informative release can be safest among equally useful ones, without naming what is
  protected, only at sufficiency.

## What an audit can and cannot show

A trained attacker gives a **lower bound** on leakage: a stronger attacker can only find more.
`pyquotient` therefore separates three levels of evidence, as the paper does (Appendix I):

* **guaranteed** — the posterior and the hard codes are computed from the embedding, so their
  true leakage cannot exceed the embedding's on any attribute. The experiment only measures the
  size of the gap; an estimated excess is an attacker error.
* **certified** — re-identification by a hard code is capped by $|c|/n$ for every attacker.
* **attacker-dependent** — comparisons between releases that are not post-processings of each
  other; agreement between attacker families is evidence, not proof.
