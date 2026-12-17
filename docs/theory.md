# Exact tools (no attacker)

These functions need no training and no estimator.

## Certify a hard code (Proposition 2)

```python
import numpy as np
from pyquotient import certificates as C

codes = post.argmax(1)                       # any deterministic release with few cells
C.cells(codes)                               # |c|
C.maximal_leakage(codes)                     # log |c| (Proposition 2c)
C.reid_bound(codes)                          # |c| / n: re-identification by any attacker
C.reid_bayes_rate(codes)                     # exact Bayes rate of an attacker who knows the mechanism
C.cell_certificate(codes, sex)               # any attacker guesses `sex` with probability <= |c| max_s P(s)
```

## Learned quotient (Proposition 3)

```python
eta = C.learned_quotient_eta(post.argmax(1), y)      # error rate of the predicted label
C.learned_quotient_utility_bound(eta, n_labels=10, I=np.log(10))
```

The predicted label is then at most `eta` more successful, for any attacker and attribute,
than any sufficient release.

## Compare two releases exactly (Proposition 1)

On a finite input space with known distributions, a release is a channel matrix
`C[x, z] = P(Z = z | X = x)`.

```python
import numpy as np
from pyquotient import DiscreteTask

post = np.array([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]])
task = DiscreteTask(px=np.full(6, 1 / 6), p_y_given_x=post[[0, 0, 1, 1, 2, 2]])

Q = task.quotient_channel()                  # the quotient: 3 classes
E = task.erasure_channel(0.5)                # E: reveals the quotient half of the time
N = task.noisy_channel_for_utility(task.utility(E))   # N: same utility, through noise

task.compare(Q, np.eye(6))                   # 'A safer': the quotient beats revealing the input
task.compare(E, N)                           # 'incomparable': Theorem 1(b)
task.deficiency(Q, N)                        # 0.0: N can be simulated from the quotient
task.deficiency(E, N)                        # > 0: N cannot be simulated from E (largest gain of any attacker)
```

## The price of universality

```python
from pyquotient import price

price.collapse_table({"Cora": [351, 217, 418, 818, 426, 298, 180]})   # Table 3
price.binary_price(tau=0.5 * price.decision_information([0.44, 0.56]), w0=0.44)   # Theorem 5
price.tolerance_bounds(tau=0.3, eps=0.01, w=[0.3, 0.3, 0.4])          # Theorem 3
price.multiclass_collapse_threshold([0.3, 0.3, 0.4])                  # Theorem 4
```
