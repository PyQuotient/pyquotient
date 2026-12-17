# Command line

Data come from one `.npz` file with one row per record:

```python
np.savez("d.npz", y=y, plain=embedding, posterior=post[:, 1:], quotient_K4=codes,
         age_q=age_q, att=att_idx, test=test_idx)
```

## `pyquotient audit`

```bash
pyquotient audit d.npz --y y \
    --release plain --release posterior --release quotient_K4 \
    --target age_q --att att --test test \
    --attackers mlp_ref,plugin --seeds 0,1,2 --html audit.html --json audit.json
```

`--release NAME=KEY` renames an array. Integer 1-D arrays are treated as discrete codes.

## `pyquotient certify`

```bash
pyquotient certify d.npz --codes quotient_K4 --target age_q
```

Prints the Proposition 2 certificates of a deterministic code.

## `pyquotient price`

```bash
pyquotient price --counts 29780,37569 --eps 0.01 --tau-fraction 0.5
```

Prints Table 3 for the given class counts and the Theorem 3 bounds.
