# Where each function comes from

Every function implements a statement of the paper or ports a script of its supplementary
material. Nothing else is computed.

## Exact results (finite tasks, known distributions)

| Function | Source |
|---|---|
| `discrete.DiscreteTask` (quotient, `utility`, `leakage`, `guess`) | Section 3 (Preliminaries) |
| `discrete.deficiency`, `is_garbling`, `compare_releases` | Prop. 1; Le Cam deficiency, App. A |
| `DiscreteTask.erasure_channel`, `noisy_channel_for_utility`, `subgroup_channel` | Thm 1(b), Thm 2; releases of App. A |
| `price.all_encoders_collapse_fraction` | Thm 2(c) |
| `price.kappa`, `lipschitz_constant`, `tolerance_bounds`, `quotient_error_bound` | Thm 3 and its full statement |
| `price.merge_gaps`, `multiclass_collapse_threshold` | Thm 4 (full statement) |
| `price.binary_price` | Thm 5 (full statement); port of `meet_measure` in `verify_quantitative.py` |
| `price.collapse_table` | Table 3; port of `table1` in `make_figures.py` |

## Certificates

| Function | Source |
|---|---|
| `certificates.cell_certificate`, `reid_bound` | Prop. 2(a) |
| `certificates.maximal_leakage` | Prop. 2(c) |
| `certificates.reid_bayes_rate` | App. I, *Stronger re-identification* |
| `certificates.learned_quotient_eta`, `learned_quotient_utility_bound` | Prop. 3 (full statement) |

## Experimental protocol

| Function | Source |
|---|---|
| `releases.quotient_codes`, `derived_codes`, `posterior_release` | `run_real_xps.py` (`quotient_codes`, `derived_codes`, `run`) |
| `witnesses.quantile_bins`, `witness_targets` | `run_real_xps.py` (`quantile_bins`, `run`) |
| `attackers.attack` and the families | `run_attacker_robustness.py` |
| `analysis.pool`, `price_curve`, `delta_sweep`, `witness_table`, `subpop_mechanism` | `analyze_real_xps.py` |
| `analysis.pick_best`, `headline`, `stability`, `task_table` | `analyze_attacker_robustness.py` |
| `analysis.downstream`, `majority_rates` | `analyze_downstream.py`, `run_task_baselines.py` |

## Checks added by the library

`Audit` refuses a decision or a target that is constant on the test split, whose normalised
leakage I(Z;S)/H(S) is undefined. The paper's scripts divide by max(H, 1e-9) and never met this
case on their datasets.
