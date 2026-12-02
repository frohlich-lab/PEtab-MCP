---
name: reading-fits
description: >-
  Reference for reading a fit: what each field of a fit result and of its diagnosis means, when
  a score or test says nothing, and DuckDB idioms for summarising the fit's tables one row per
  group.
---

# Reading a fit

## Scores

- `neg_log_likelihood`, `chi2`, `n_data_points`.
- `bic`, `aic`, `aicc`, `caic`, `hqc`, `tic` are `2·nll + penalty`, lower is better, each at its
  textbook weight. `criterion` names the one models are ranked by, `criterion_value` is its value.
- `k` = `n_estimated` (estimated parameter rows) + `hardcoded_constants` (the numeric literals in
  the model's math, each distinct value charged once).
⦃- `chi2_dof`, `reduced_chi2`, `chi2_gof_pvalue` mean something only with a KNOWN noise level.
  With estimated sigmas chi2 sits near `n_data_points` by construction.
⦄- Fitted values are LINEAR whatever the estimation scale; `parameter_scales` gives each scale.
- A change's result lists only what is new since the parent version in
  `fitted_parameters_changed`⟦, `parameter_scales` and `merge_hints`⟧⟪ and `parameter_scales`⟫, only flagged sigmas in
  `noise_sigma_report`, and three flagged observables in `residual_structure`, with
  ⟦`n_merge_hints` and `n_flagged_observables` the full counts⟧⟪`n_flagged_observables` the full count⟫; its pins split into
  `parameters_newly_at_bound` and `parameters_still_at_bound`. A fit summary has them all.
⦃- `is_new_best`: this version became the best model, `progress.best_version`, the lowest score
  so far. A lower score that did not carries `new_best_declined`, saying why.
⦄
## Flags

- `parameters_at_bound`: fitted values within ~1% of a bound, on their estimation scale. Widen
  at most once. A parameter that re-pins after a widening is unidentifiable and its optimum
  unbounded, often an exponent faking a mechanism the model lacks: remove its term, or leave it
  pinned. Its limit is safe only for some roles (an exponent's is a step function).
- `noise_sigma_report`: each estimated noise sigma's `effective_sigma`, with a `status` of `ok`,
  `inflated` (above `upper_bound_cap`: a fraction of its observables' measurement std, raised to a
  multiple of their replicate scatter), `collapsed` (below a fraction of that scatter; only with
  replicates), or `unknown`. `data_noise_estimate` is that scatter where `data_noise_method` is
  `replicate`, else a level from successive differences, biased HIGH.
  `noise_sigma_inflated` / `noise_sigma_collapsed` with `noise_sigma_advice` flag either case: an
  inflated sigma absorbs misfit, a collapsed one overfits the noise, and either way the score is
  not genuine adequacy. The fix is the model's form, not the noise.
- `residual_structure`: the verdict over the residual tests, with a replicate lack-of-fit arm
  where the design has replicates. A flag marks where the fit is off, not proof of a better form,
  and stops nothing. Its `sigma_heterogeneity` names the sigmas whose `p` (below) survives Holm.
⟦- `merge_hints`: the cheapest few ties (below).
⟧
## Diagnosis: residuals

- Per observable: `chi2`, `mean_weighted_residual` (bias: far from 0 is a systematic over- or
  undershoot), the worst |residual|, `sign_test` (bias) and `runs_test` (time trend, serial
  correlation), each with `p` and `low_power`. They read only residual SIGNS, so no sigma rescales
  them, but an estimated scale or offset takes up a series' bias and few points leave them little
  power: a `low_power` non-significant result is weak evidence, not a pass.
- `sigma_heterogeneity`: per estimated sigma, `p` that the series it covers share one spread of
  weighted residuals, and the `worst` series by `rms` (about 1 over the whole sigma). A series far
  above 1 is what the sigma was inflated for: look at that experiment first. A pointer, not a
  verdict, `low_power` as above. `noise_sigma.fitted_over_data_noise` ranks the same question
  per sigma.
- On a problem with many observables the table keeps `max_observables` rows by chi2, up to 3 more
  by |bias| and up to 6 more carrying a `structure_flag`; `omitted` says what was dropped.
  Aggregating over it aggregates a worst-first subsample.
- A model that is not built yet reports a `status` and no rows.

## Diagnosis: parameters

`identifiability` describes `version`'s fit: `available: false` before one, `stale: true` once a
different structure is in the working state.

- Per parameter: `se_scaled`, `fold_uncertainty`, `at_bound`, and `multistart_std` (how far it
  wanders across near-optimal starts, a model-free check); `correlations` and
  `partial_correlations`; `flat_directions`, the parameter combinations the data cannot pin;
  `candidates` ranks the parameters to cut. The FIM is local: read it with the multistart spread.
- `merge_candidates` estimates tying a pair to one value: `dnll`, `dscore` (negative when the
  merge lowers the score), `move_scaled` (how far the tie moves a parameter; ⟦a hint⟧⟪a tie⟫ moving a decade
  or more is `price_unreliable`), valid at its `priced_at_version` only. Only pairs the model's
  math reads, of one role and scale, neither at a bound, are priced: absent is not dear.

## SQL: one row per group

In a `GROUP BY` every selected expression is an aggregate or a grouping key: a window function
(`... OVER (...)`) is per row and cannot appear, and aggregates do not nest. `ORDER BY` goes
INSIDE the aggregate's parentheses (`first(measurement ORDER BY time)`), `FILTER` after them
(`count(*) FILTER (WHERE time > 0)`); neither hangs on a scalar function like `log10`.

| what | aggregate |
|---|---|
| value at earliest / latest time | `arg_min(measurement, time)` / `arg_max(measurement, time)` |
| peak and when | `max(measurement)` / `arg_max(time, measurement)` |
| trend | `regr_slope(measurement, time)`, `corr(time, measurement)` |
| spread | `stddev_samp`, `var_samp` (there is no `var`) |

```sql
SELECT observable_id, experiment_id, count(*) AS n,
       arg_min(measurement, time) AS y_at_t0, max(measurement) AS y_peak,
       arg_max(time, measurement) AS t_peak, regr_slope(measurement, time) AS slope
FROM measurements GROUP BY observable_id, experiment_id

SELECT observable_id, count(*) AS n, sum(residual_weighted * residual_weighted) AS chi2
FROM simulations WHERE residual_weighted IS NOT NULL
GROUP BY observable_id ORDER BY chi2 DESC
```

DuckDB is not SQLite or pandas: check that a function exists before leaning on it.
`optimization_starts` holds one row per start (`start` 0 is the best), `optimization_trace` the
objective per start and iteration.
