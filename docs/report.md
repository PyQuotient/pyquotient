# Reading the report

`result.summary()` prints the report; `result.to_html(path)` writes it as a page and
`result.to_json(path)` saves everything (reload with `AuditResult.from_json`);
`result.to_markdown(path)` and `result.to_latex(path)` give the releases table for a README, a
notebook or a paper, and `pyquotient.viz` draws it (see [Figures and exports](figures.md)). Each section is
an analysis of the paper.

## Releases

| Column | Meaning |
|---|---|
| u | utility $I(Z;Y)$ divided by the best utility in the pool (paper attacker, clipped at 0) |
| accuracy, log-loss, ECE | decision head of the attacker chosen on validation (Tables 6 and 10) |
| mean leakage | $I(Z;S)/H(S)$ averaged over the natural (non-witness) targets |

Leakage is normalised by the attribute's entropy: 0 means nothing detectable, 1 means the
attribute is fully recovered.

## Near sufficiency: posterior and finest hard code against the embedding

For each target, is the posterior's leakage at most the embedding's? The report gives the share
of targets with no tolerance and within 0.01, the largest excess and the mean leakage, for the
paper's attacker and for the strongest one (Table 4). Here the mean leakage is taken over all
targets, witnesses included, as in Table 2 of the paper; the releases table above averages over
the natural targets only, so the two means differ when the witnesses leak.

!!! note "An excess here is an attacker error"
    When the posterior is computed from the embedding, its true leakage cannot exceed the
    embedding's on any target. A positive excess means the attacker on the embedding was weaker
    than the one on the posterior, or the test split is small. The paper observes this on the
    two smallest graphs.

## Below sufficiency

For each utility level $\tau$, among the releases with $u \ge \tau$, over all targets (natural
and witnesses, as in Table 2 of the paper):

* **price** — the smallest, over releases, of the largest excess over the per-target minimum.
  It is 0 only if one release is the least leaking on every target.
* **least leaking on some target** — how many different releases win at least one target.
  Two or more means no release is safest everywhere, as Theorems 1 and 2 predict.
* **tolerance sweep** — the share of $\tau$ kept by the best single release that stays within
  $\delta$ of the minimum on every target.

## Does the ordering depend on the attacker?

For pairs of releases and targets that the paper's attacker separates by more than 0.01: the
share on which another attacker family agrees, ties, or reverses the order (Table 5).

## At matched task performance

Shown when `groups` is given: for each group (embedding, posterior, hard codes, ...), the
release closest to the embedding in accuracy (Table 6) or log-loss (Table 10), with its mean
leakage.

## Certificates of the discrete releases

For each hard code on the test split: the number of cells $|c|$, the re-identification bound
$|c|/n$ (Proposition 2) and the exact Bayes rate of an attacker who knows the release mechanism.
These hold for every attacker. Continuous releases (embedding, posterior) have no certificate.

## The price of universality for this label marginal

Table 3 of the paper for your class counts: below which share of the label information no
informative release is universally safe, against all encoders (Theorem 2) and against codes of
the quotient (Theorems 4 and 5).
