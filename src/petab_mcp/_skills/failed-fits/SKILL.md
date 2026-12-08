---
name: failed-fits
description: >-
  What to do when a fit itself fails rather than the model: reading its exit flags, inspecting
  the objective's gradient at any point of the last fit (`get_gradient`), and refitting with
  other solver tolerances, time or iteration limits or warm starts (`make_changes`'
  `fit_settings`).
---

# When the fit itself fails

A score says how well the model fits only where the fit found its optimum. Read the fit before
judging the structure on it:

- `exitflag_counts`: `FTOL`/`GTOL`/`XTOL` converged; `MAXTIME` ran out of the per-start time limit;
  `MAXITER` out of iterations; `NOT_FINITE` stopped on an objective or gradient that is not a
  number; `DELTA_TOO_SMALL` the trust region collapsed, often on a gradient that is wrong.
  `starts_at_best` counts the fresh starts that found the best value.
- An `objective_note` saying re-simulating the optimum gives another value: the fit is not scored.
- `get_gradient` evaluates the last fit's objective and its gradient (AMICI's sensitivities) at a
  point you pick: its optimum, the table it started from (`nominal`), where a start began or ended
  (`start_begin`/`start_end`, `start` numbered as `optimization_starts.start`), or your own
  `values`. It works on a fit whose every start failed, which no version holds. `non_finite` names
  the parameters whose derivative is not a number there, `simulation_failures` the experiments
  AMICI failed in, and `projected_gradient_norm` should be near 0 at a true optimum.
  `finite_differences=true` checks each sensitivity against a central difference; one that
  `disagree`s means the optimizer follows a wrong gradient.
- `make_changes`' `fit_settings` change how ONE refit runs, never the model (no model route: it
  refits the current model; `base_version=N` refits N's):

  | symptom | setting |
  |---|---|
  | most starts `MAXTIME` | `per_start_timeout` up, or `rtol`/`atol` looser |
  | starts `MAXITER` | `max_iterations` up |
  | sensitivities `disagree`, `DELTA_TOO_SMALL`, or a re-simulation that does not reproduce the optimum | `rtol`/`atol` tighter (and the `_steady_state` pair for a pre-equilibration) |
  | every warm start lands in the parent's basin, fresh ones do not | `warm_start_fraction` down, 0 for all fresh |

  A fit at your own tolerances is scored at the server's, as every version is, so its
  `criterion_value` stays comparable; `neg_log_likelihood_at_fit_tolerances` is what the optimizer
  reached at yours, and a large gap between the two says the model's optimum depends on the
  integration, not on the data. A model that only simulates at loosened tolerances cannot be
  scored: fix the stiffness (bounds that allow extreme rates, a badly scaled state) instead. The
  next fit is at the defaults again, and the version's `fit_settings` record what its fit used.
- A `NOT_FINITE` gradient is usually the model's: a power with an estimated exponent of a state
  at or below 0, or a rate that is 0/0 somewhere inside the bounds. One that `get_gradient` finds
  finite again at a looser `atol` was the solver's: the sensitivities could not be integrated that
  tightly.
