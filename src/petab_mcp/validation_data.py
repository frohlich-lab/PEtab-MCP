"""Score a model against HELD-OUT measurements — the predictive check, in one of two modes.

NOT :mod:`petab_mcp.validation`, which lints a PEtab problem for structural errors.

* **fixed-θ** (:func:`score_problem`) — the same problem under experiments the training set does
  not cover, so the fitted parameters carry over and the model is EVALUATED at them (an input
  given as pulses and ramps; other cell types, which bring new values of the training table's
  inputs). Nothing is fitted, and no inner solve either.
* **transfer** (:func:`refit_problem`) — the same MECHANISM on a different system, whose parameters
  are not the training ones (another population). The fitted point means nothing there, so both the
  candidate and the reference structure are REFIT on the held-out data and compared by nll and by
  BIC over ``k`` estimated parameters and ``n`` held-out rows. A held-out set that brings its own
  parameter table IS a transfer set (:class:`HeldOut`).

One implementation serves both sides: the candidate through the server tool, the reference through
the same functions called by whoever runs the session, so no solver setting or chi2 convention can
drift between the two numbers that get subtracted. Report-only — the caller records it and never
gates on it, and the tool is left out of the agent's tool set (see
``server._register_validation_data_tools``). Rationale in ``docs/RATIONALE.md``.

A held-out set is PEtab v2 (:func:`read_held_out`). A v1 set names conditions, not experiments, and
which experiment a v1 condition becomes depends on the upgrade of the training problem; so it is
converted together with that problem, before it reaches the server, and refused here
(:data:`STATUS_V2_REQUIRED`). Unlike under v1, a held-out view usually needs its OWN compiled module: AMICI's v2 import compiles every experiment into the
model as events (see :meth:`problem.WorkingProblem.module_fingerprint`), so a view is built beside
the training module whenever its design differs (:func:`_build_target`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from petab.v2.C import (
    CONDITION_ID,
    ESTIMATE,
    EXPERIMENT_ID,
    LOWER_BOUND,
    NOMINAL_VALUE,
    OBSERVABLE_ID,
    OBSERVABLE_PARAMETERS,
    PARAMETER_SEPARATOR,
    TARGET_ID,
    UPPER_BOUND,
)

from .problem import (
    PARAMETER_SCALE,
    V1_SIMULATION_CONDITION_ID,
    as_bool,
    split_overrides,
)
from .reconcile import INNER_TYPE_SCALING, formula_identifiers, solvable_parameters


#: ``status`` values a score can come back with — named rather than folded into ``nll: None``,
#: because each is a distinct thing to see across many scores:
#:
#: * ``ok`` — integrated on the held-out conditions and scored.
#: * ``no_data`` — no held-out measurements.
#: * ``table_mismatch`` — the table names an observable or experiment the problem does not have.
#: * ``flattening_required`` — see :func:`_unsupported_reason`, or a held-out scaling with no
#:   closed form (:func:`_unsolvable_reason`).
#: * ``non_finite`` — could not be integrated there, or the likelihood diverged. A simulation is
#:   retried at :data:`RETRY_SOLVER` first; a transfer multistart is not. A result about the model,
#:   not an infrastructure failure.
STATUS_OK = "ok"
STATUS_NO_DATA = "no_data"
STATUS_TABLE_MISMATCH = "table_mismatch"
STATUS_FLATTENING_REQUIRED = "flattening_required"
STATUS_NON_FINITE = "non_finite"
#: * ``input_missing`` — transfer only: the held-out system changes a FIXED input the candidate has
#:   no fixed parameter to receive. A finding about the model, not a table error.
STATUS_INPUT_MISSING = "input_missing"
#: * ``v2_required`` — the held-out set is PEtab v1: its measurements name conditions
#:   (``simulationConditionId``), not experiments. Convert it with libpetab's ``petab1to2``,
#:   together with the training problem, so the two name their experiments alike.
STATUS_V2_REQUIRED = "v2_required"

#: ``mode`` values a score carries — which of the two comparisons it is (module docstring);
#: a caller reads it to refuse subtracting across kinds.
MODE_FIXED = "fixed"
MODE_TRANSFER = "transfer"

#: The solver settings a held-out simulation is retried at where the fit's leave it non-finite: the
#: Figure 3 audit's. A state raised to
#: an estimated non-integer power dips below 0 in a held-out pulse at the fit's atol of 1e-10 and
#: goes NaN; the audit integrated 9 of 11 such fujita models (PEtab-MCP#323). Each score records
#: the settings of every attempt in order as ``tolerances`` (:func:`_solver_at`).
RETRY_SOLVER = {"atol": 1e-16, "rtol": 1e-14, "max_steps": 200_000}


def _solver_at(pp, settings: dict | None) -> dict[str, float]:
    """Put ``pp``'s AMICI solver at the fit's settings
    (:func:`fitting._apply_amici_solver_defaults`), then at ``settings`` where given, and return
    what it integrates at: ``{atol, rtol, max_steps}``, read back from the solver."""
    from .fitting import _apply_amici_solver_defaults

    _apply_amici_solver_defaults(pp)
    solver = pp.objective.amici_solver
    if settings is not None:
        solver.set_absolute_tolerance(settings["atol"])
        solver.set_relative_tolerance(settings["rtol"])
        solver.set_max_steps(settings["max_steps"])
    return {
        "atol": float(solver.get_absolute_tolerance()),
        "rtol": float(solver.get_relative_tolerance()),
        "max_steps": int(solver.get_max_steps()),
    }


@dataclass(frozen=True)
class HeldOut:
    """A held-out set as read from disk: the measurements, plus the condition, experiment and
    parameter tables it brings with it, if any.

    ``parameter_df`` is what makes it a TRANSFER set — the statement that the parameter values are
    not the training ones, which is exactly when evaluating the fitted point is meaningless. No
    separate mode flag, because a flag and a table can disagree and the table is the fact.
    ``condition_df``/``experiment_df`` are the set's own design: for a transfer fit they REPLACE
    the training ones; for a fixed-θ set they hold what the set ADDS — conditions setting new
    values of the inputs the training table already sets, and the experiments that apply them
    (:func:`_with_held_out_design`) — and ``None`` means the training table already has it.
    ``units`` names the SYSTEMS a transfer set is refit on — ``{experimentId: unitId}``,
    e.g. three cell types each with its treated and untreated experiment — and ``None``
    refits the whole table as one system.
    """

    measurement_df: Any
    condition_df: Any = None
    parameter_df: Any = None
    units: Any = None
    experiment_df: Any = None

    @property
    def mode(self) -> str:
        return MODE_TRANSFER if self.parameter_df is not None else MODE_FIXED


#: The files a held-out set ships beside its measurements, read back by :func:`read_held_out`;
#: whoever writes a set and this reader agree through these names and nowhere else.
HELD_OUT_CONDITIONS = "conditions.tsv"
HELD_OUT_EXPERIMENTS = "experiments.tsv"
HELD_OUT_PARAMETERS = "parameters.tsv"
HELD_OUT_UNITS = "units.tsv"


def _v1_reason(measurement_df) -> str | None:
    """Why ``measurement_df`` cannot be scored here (:data:`STATUS_V2_REQUIRED`), or ``None``."""
    if measurement_df is None or V1_SIMULATION_CONDITION_ID not in measurement_df.columns:
        return None
    return (
        f"the held-out set is PEtab v1: its measurements name {V1_SIMULATION_CONDITION_ID}, not "
        f"{EXPERIMENT_ID}. Convert it with libpetab's petab1to2, together with the training "
        "problem so that the two name their experiments alike"
    )


def _unsupported_reason(problem, view) -> str | None:
    """Why this pair of problems cannot be scored against each other, or ``None``.

    The one structural limit is FLATTENING: a training and a held-out table that both need
    ``petab.flatten_timepoint_specific_output_overrides`` generally flatten to different observable
    sets, so the compiled module does not describe both and the two likelihoods are expressed over
    different vocabularies. Refused loudly rather than rebuilt, because the comparability problem
    survives the rebuild.

    Unreachable when whoever assembles the held-out set refuses such a problem there (which is
    where the UNFLATTENED problem is still available), and kept as a cheap guard for any caller
    that does not.
    """
    from .fitting import needs_flattening

    for label, prob in (("the problem's own", problem), ("the held-out", view)):
        if needs_flattening(prob):
            return (
                f"{label} measurement table needs petab flattening, so the two sides would be "
                "scored over different observable sets (see validation_data._unsupported_reason)"
            )
    return None


def _table_mismatch(problem, measurement_df) -> str | None:
    """Names in the held-out table that the problem does not define, or ``None``.

    Every observable and experiment a held-out set references must exist in the tables it is
    scored with; one that does not means the table was built against a different problem, which
    would otherwise surface deep inside AMICI's import.
    """
    known_obs = {str(i) for i in getattr(problem.observable_df, "index", ())}
    edf = problem.experiment_df
    known_exp = set() if edf is None else {str(e) for e in edf[EXPERIMENT_ID]}
    problems = []
    unknown = sorted({str(v) for v in measurement_df[OBSERVABLE_ID]} - known_obs)
    if unknown:
        problems.append(f"observable(s) {unknown} are not in the observable table")
    seen = {str(v) for v in measurement_df[EXPERIMENT_ID] if isinstance(v, str) and v}
    unknown = sorted(seen - known_exp)
    if unknown:
        problems.append(f"{EXPERIMENT_ID} {unknown} are not in the experiment table")
    return "; ".join(problems) or None


def _with_held_out_design(view, condition_df, experiment_df) -> str | None:
    """Add a fixed-θ set's own conditions and experiments to ``view``'s tables, or say why they
    cannot be added.

    A held-out condition sets new VALUES of inputs the training table already sets (another cell
    type's protein abundances, a knockdown level), which a model that takes those inputs predicts
    without a refit. A new TARGET is a new input, i.e. a different model, and a condition id the
    training table already defines would redefine a condition the model was fitted under; both are
    refused. A held-out experiment either is new or repeats a training one exactly; one that
    redefines a training experiment is refused. Shared by the server's scorer and whoever assembles
    a held-out set, as its setup check, so the two cannot disagree about what a fixed-θ set may
    bring.
    """
    import pandas as pd

    if condition_df is not None and len(condition_df):
        mine = view.condition_df
        if mine is None or not len(mine):
            return (
                "the held-out set brings a condition table but the problem has none, so there is "
                "no set of inputs to line the two up by"
            )
        new_targets = sorted(set(condition_df[TARGET_ID].astype(str)) - set(mine[TARGET_ID]))
        if new_targets:
            return (
                f"the held-out conditions set {new_targets}, which no condition of the problem "
                "sets; a condition target is a model input, so the two tables describe different "
                "models"
            )
        redefined = sorted(set(condition_df[CONDITION_ID].astype(str)) & set(mine[CONDITION_ID]))
        if redefined:
            return (
                f"held-out condition(s) {redefined} are already in the problem's condition table; "
                "a fixed-θ set adds conditions, it does not redefine the ones the model was "
                "fitted under"
            )
        view.condition_df = pd.concat([mine, condition_df[list(mine.columns)]], ignore_index=True)
    if experiment_df is not None and len(experiment_df):
        mine = view.experiment_df
        theirs = experiment_df
        if mine is not None and len(mine):
            shared = set(theirs[EXPERIMENT_ID]) & set(mine[EXPERIMENT_ID])
            for exp in sorted(shared):
                if _periods(mine, exp) != _periods(theirs, exp):
                    return (
                        f"held-out experiment {exp!r} is already in the problem's experiment "
                        "table with different periods; a fixed-θ set adds experiments, it does "
                        "not redefine the ones the model was fitted under"
                    )
            theirs = theirs[~theirs[EXPERIMENT_ID].isin(shared)]
            view.experiment_df = pd.concat([mine, theirs[list(mine.columns)]], ignore_index=True)
        else:
            view.experiment_df = theirs.copy()
    return None


def _periods(experiment_df, experiment_id) -> list[tuple]:
    """``experiment_id``'s periods as ``(time, condition)`` pairs, comparable across tables."""
    rows = experiment_df[experiment_df[EXPERIMENT_ID] == experiment_id]
    return sorted(
        (float(t), c if isinstance(c, str) else "")
        for t, c in zip(rows["time"], rows[CONDITION_ID])
    )


#: Bounds pyPESTO clips an analytically-solved scaling to (it honours the parameter table's
#: bounds, verified: a too-tight box returns the bound itself). 0 below, because a gel's scale
#: factor is non-negative — a model whose prediction ANTI-correlates with the blot gets s = 0, i.e.
#: "predicts nothing usable", not a sign flip that would flatter it — and effectively unbounded above.
HELD_OUT_SCALING_UPPER_BOUND = 1e12


def held_out_scalings(problem, measurement_df) -> "set[str]":
    """The ``observableParameters`` overrides in the held-out table that ``problem`` does NOT
    define — the per-blot scale factors of a held-out Western blot. Empty for a set whose held-out
    rows re-use the shipped scalings (measured on the calibration's scale).

    A name an override reads counts when it is not a parameter-table row and not a model entity;
    anything else is an ordinary PEtab override and left alone. :func:`_unsolvable_reason` says
    whether each is a scale the server can solve.
    """
    if measurement_df is None or OBSERVABLE_PARAMETERS not in measurement_df.columns:
        return set()
    known = {str(i) for i in getattr(problem.parameter_df, "index", ())}
    model = getattr(problem, "model", None)
    overrides = [v for cell in measurement_df[OBSERVABLE_PARAMETERS] for v in split_overrides(cell)]
    names = set().union(*(formula_identifiers(v) for v in overrides if isinstance(v, str)))
    return {n for n in names - known if model is None or not model.has_entity_with_id(n)}


def _without_extraneous(view):
    """``view``'s parameter table minus the rows petab's lint would call EXTRANEOUS.

    Swapping a held-out table in retires the overrides the training rows carried (e.g. 79
    per-gel scalings), and petab refuses a parameter table with rows nothing references — the
    same lint that protects every other swap, so it is satisfied rather than disabled. Only rows
    the held-out problem cannot use are dropped; the kinetics stay, and a caller's vector is
    matched to what remains BY NAME (:func:`_reduced_from_named`).
    """
    if getattr(view, "model", None) is None:
        return view.parameter_df
    from petab.v2.lint import get_valid_parameters_for_parameter_table

    valid = get_valid_parameters_for_parameter_table(view.to_petab())
    return view.parameter_df.loc[[pid for pid in view.parameter_df.index if pid in valid]]


def _fix_at_point(view, x_full, x_names) -> None:
    """Cut ``view`` down to what its measurements use and fix every parameter at the point it is
    scored at, so that it is a valid PEtab problem of its own.

    A fixed-θ view starts from the training tables, and a held-out set that measures part of them
    leaves rows nothing references — a held-out experiment measured on one day of several uses
    only that day's scale, offset and noise rows — which libpetab's lint refuses as EXTRANEOUS
    when pyPESTO imports the view. So the view keeps the experiments its rows were measured in, the
    conditions those experiments apply, and the parameter rows the lint keeps for what is left
    (:func:`_without_extraneous`). Every remaining row is then fixed: at the caller's ``x_full``
    (on its estimation scale, matched by name, :func:`_reduced_from_named`) where the table
    estimates it, at its ``nominalValue`` otherwise. pyPESTO then builds the view with no free
    coordinates, so no vector has to be lined up with its names. Deliberately not the training
    problem's free/fixed split: the view never shares the training module (:func:`_build_target`),
    which a view cut down to the measured design would all but never do anyway.
    """
    import types

    from .problem import unscale

    measured = set(view.measurement_df[EXPERIMENT_ID].astype(str))
    if view.experiment_df is not None:
        edf = view.experiment_df
        view.experiment_df = edf[edf[EXPERIMENT_ID].astype(str).isin(measured)].reset_index(
            drop=True
        )
        if view.condition_df is not None:
            applied = set(view.experiment_df[CONDITION_ID].astype(str))
            cdf = view.condition_df
            view.condition_df = cdf[cdf[CONDITION_ID].astype(str).isin(applied)].reset_index(
                drop=True
            )
    pdf = _without_extraneous(view).copy()
    if x_full is not None:
        free = [i for i, e in enumerate(pdf[ESTIMATE]) if as_bool(e)]
        rows = types.SimpleNamespace(x_names=list(pdf.index), x_free_indices=free)
        for i, value in zip(free, _reduced_from_named(rows, x_full, x_names)):
            pid = pdf.index[i]
            pdf.loc[pid, NOMINAL_VALUE] = unscale(value, pdf.loc[pid, PARAMETER_SCALE])
    pdf[ESTIMATE] = False
    view.parameter_df = pdf


def _build_target(view, reference, build_dir, model_name) -> dict[str, str]:
    """The pyPESTO output kwargs ``view`` is built under: the caller's pair when ``view`` compiles
    to the same module as ``reference`` (the problem that pair was built for), a sibling keyed by
    the view's module fingerprint otherwise — a module compiled for another design is silently
    wrong for this one (see the module docstring)."""
    tag = view.module_fingerprint()
    if reference is not None and tag == reference.module_fingerprint():
        return {"output_folder": str(build_dir), "model_name": model_name}
    folder = Path(build_dir).with_name(f"{Path(build_dir).name}_{tag[:8]}")
    return {"output_folder": str(folder), "model_name": f"{model_name}_{tag[:8]}"}


def _with_scaling_rows(view, scalings):
    """``view`` as pyPESTO's hierarchical importer takes it: the held-out ``scalings`` appended to
    the parameter table as estimated ``parameterType: scaling`` rows, and everything the model
    already has at the value :func:`_fix_at_point` fixed it at."""
    import pandas as pd
    from petab.v2.C import PARAMETER_ID
    from pypesto.C import PARAMETER_TYPE, InnerParameterType

    from .problem import LIN

    rows = pd.DataFrame(
        {
            PARAMETER_SCALE: LIN,
            LOWER_BOUND: 0.0,
            UPPER_BOUND: HELD_OUT_SCALING_UPPER_BOUND,
            NOMINAL_VALUE: 1.0,
            ESTIMATE: True,
            PARAMETER_TYPE: InnerParameterType.SCALING,
        },
        index=pd.Index(sorted(scalings), name=PARAMETER_ID),
    )
    mine = view.parameter_df.assign(**{PARAMETER_TYPE: None})
    return view.replace(parameter_df=pd.concat([mine, rows]))


def _unsolvable_reason(hier, scalings) -> str | None:
    """Why the ``scalings`` of :func:`_with_scaling_rows`'s ``hier`` cannot be solved, or ``None``.
    pyPESTO refuses most such sets itself, but solves a scale the noise reads through the
    observable's id (``0.1*obs_B``) as if it did not, silently. An observable elsewhere whose noise
    is not normal is no reason: only the scalings are read off the hierarchical problem, and the
    likelihood off the joint one."""
    solvable = solvable_parameters(hier)
    refused = sorted(s for s in scalings if solvable.get(s) != INNER_TYPE_SCALING)
    return (
        f"the held-out scaling(s) {refused} cannot be solved analytically: each must be the one "
        "factor of `scaling * expression + number`, the formula of an observable whose noise is "
        "normal and does not read it"
        if refused
        else None
    )


def _solve_held_out_scalings(hier, *, target, settings) -> tuple[dict | None, dict]:
    """The held-out scalings of ``hier`` (:func:`_with_scaling_rows`) at their analytical optimum,
    or ``None`` when the objective is not finite there; with the solver's settings
    (:func:`_solver_at`).

    pyPESTO's inner solver returns the least-squares scale per row group — the same machinery
    :func:`petab_mcp.fitting._build_hierarchical_problem` uses for a fit. ``target`` names the
    build for a view (see :func:`_build_target`).
    """
    import numpy as np
    from pypesto.C import FVAL, INNER_PARAMETERS

    from .fitting import pypesto_problem

    pp = pypesto_problem(hier, {**target(hier), "hierarchical": True})
    used = _solver_at(pp, settings)
    # The scalings are the only estimated rows, and they are inner: no outer coordinates.
    ret = pp.objective(np.zeros(0), sensi_orders=(0,), return_dict=True)
    if not np.isfinite(float(ret[FVAL])):
        return None, used
    ids = pp.objective.calculator.get_interpretable_inner_par_ids()
    return {str(i): float(v) for i, v in zip(ids, ret[INNER_PARAMETERS])}, used


def _with_solved_scalings(cells, solved: dict):
    """``observableParameters`` cells with each solved scaling id replaced by its NUMBER, so the
    joint objective sees a plain numeric override and no parameter-table row is needed for it."""
    import pandas as pd

    def one(cell):
        if pd.isna(cell):
            return cell
        toks = [t.strip() for t in str(cell).split(PARAMETER_SEPARATOR)]
        return PARAMETER_SEPARATOR.join(repr(solved[t]) if t in solved else t for t in toks)

    return cells.map(one)


def _reduced_from_named(pp, x_full, x_names) -> "list[float]":
    """``pp``'s REDUCED vector from a caller's FULL vector, matched by NAME — ``pp`` being
    anything with ``x_names`` and ``x_free_indices``, here a view's parameter rows
    (:func:`_fix_at_point`).

    By name rather than by list equality because ``pp.x_names`` is not always the caller's list:
    a held-out view carries only the parameter rows its measurements use (petab refuses a
    parameter table with rows nothing references), so ``pp.x_names`` can be a strict subset.
    Requiring the two lists to be equal would refuse such a call outright, while matching by name
    serves it and still refuses the thing worth refusing: a name ``pp`` needs that the caller did
    not supply, which is what a silently re-ordered vector looks like from here.

    Arity is checked FIRST and reported as its own failure. The name matching below would
    otherwise truncate a short vector to the names it happens to cover — and the caller would be
    told its NAMES were wrong when what it actually passed was a vector already reduced to free
    coordinates. Two different mistakes; only this one is about length.
    """
    if len(x_full) != len(x_names):
        raise ValueError(
            f"score_problem: x_full has {len(x_full)} value(s) for {len(x_names)} name(s); it "
            "must be the FULL vector (fixed parameters included), in x_names order"
        )
    values = {str(n): float(v) for n, v in zip(x_names, x_full)}
    missing = [str(n) for n in pp.x_names if str(n) not in values]
    if missing:
        raise ValueError(
            "score_problem: the caller's x_names do not match the held-out problem's (it needs "
            f"{missing[:5]}{'...' if len(missing) > 5 else ''}); the vector would be evaluated "
            "permuted"
        )
    full = [values[str(n)] for n in pp.x_names]
    free = getattr(pp, "x_free_indices", None)
    return [full[i] for i in free] if free is not None else full


def score_problem(
    problem,
    measurement_df,
    *,
    build_dir: str | Path,
    model_name: str,
    x_full: "list[float] | None" = None,
    x_names: "list[str] | None" = None,
    condition_df=None,
    experiment_df=None,
) -> dict[str, Any]:
    """Evaluate ``problem``'s model at ONE fixed parameter point against ``measurement_df``.

    ``problem`` supplies everything but the data, and its ``nominalValue``\\ s are the point —
    which is where every fit writes its optimum back, unless ``x_full`` overrides. Nothing is
    optimised: the problem scored is a view on what the held-out rows use, with every parameter
    fixed at that point (:func:`_fix_at_point`).

    ``build_dir``/``model_name`` name the pyPESTO output target — pass the pair the TRAINING
    problem was built with: a view that compiles to the same module reuses it, and one whose
    design differs is built beside it (:func:`_build_target`).

    ``x_full``/``x_names`` (both or neither) give the point explicitly, on each parameter's
    estimation scale in ``x_names`` order — for a caller holding a fitted vector that is NOT in the
    table, e.g. a reference multistart's winning start. Matched to this problem's own names rather
    than assumed aligned, and every name the problem needs must be supplied
    (:func:`_reduced_from_named`): a silent re-ordering or truncation would report a plausible,
    wrong likelihood.

    ``condition_df``/``experiment_df`` are the held-out set's own design — what it ADDS to the
    problem's (:class:`HeldOut`, :func:`_with_held_out_design`); ``None`` where the training table
    already has it. A v1 ``measurement_df`` (simulation condition ids) is refused
    (:data:`STATUS_V2_REQUIRED`).

    The model is evaluated at the fit's solver settings and, where that is not finite, again at
    :data:`RETRY_SOLVER`; ``tolerances`` lists the settings of each attempt in order, so the last
    is the one an ``ok`` score was taken at.

    Returns ``{status, nll, n, chi2, n_experiments, observables, records, tolerances}``,
    ``{status, reason, tolerances}`` for :data:`STATUS_NON_FINITE`, or ``{status, reason}``.
    ``chi2`` is the sum of squares of AMICI's weighted residual vector (via
    :meth:`engine.AmiciEngine._res_from_rdatas`), ``None`` where AMICI did not populate it.
    ``records`` holds one row per held-out measurement, built as the training ``simulations.json``
    rows are (:meth:`engine.AmiciEngine._records_from_rdatas`).
    """
    if (x_full is None) != (x_names is None):
        raise ValueError("score_problem: pass both x_full and x_names, or neither")
    # Arity UP FRONT: it is a pure statement about the caller's two arguments and needs no
    # problem, so a bad call is refused even where the table would be declined first.
    # `_reduced_from_named` re-checks it for callers that reach it directly.
    if x_full is not None and len(x_full) != len(x_names):
        raise ValueError(
            f"score_problem: x_full has {len(x_full)} value(s) for {len(x_names)} name(s); it "
            "must be the FULL vector (fixed parameters included), in x_names order"
        )
    if measurement_df is None or len(measurement_df) == 0:
        return {"status": STATUS_NO_DATA, "reason": "the held-out measurement table is empty"}
    v1 = _v1_reason(measurement_df)
    if v1:
        return {"status": STATUS_V2_REQUIRED, "reason": v1}

    # A new problem, fresh tables: the model is shared (it is what we are scoring, and deep-copying
    # an SBML document per call is pure cost), but every dataframe pyPESTO reads is this call's own,
    # so nothing downstream can mutate the caller's session state.
    view = problem.replace(measurement_df=measurement_df)
    for name in ("condition_df", "experiment_df"):
        if getattr(problem, name) is not None:
            setattr(view, name, getattr(problem, name).copy())
    mismatch = _with_held_out_design(view, condition_df, experiment_df) or _table_mismatch(
        view, measurement_df
    )
    if mismatch:
        return {"status": STATUS_TABLE_MISMATCH, "reason": mismatch}
    # A curated held-out blot names its own scale factor, which no training measurement can
    # inform; those tokens, and only those, are solved below (see the module docstring).
    scalings = held_out_scalings(problem, measurement_df)

    def target(v) -> dict[str, str]:
        return _build_target(v, problem, build_dir, model_name)

    unsupported = _unsupported_reason(problem, view)
    if unsupported:
        return {"status": STATUS_FLATTENING_REQUIRED, "reason": unsupported}
    _fix_at_point(view, x_full, x_names)
    hier = _with_scaling_rows(view, scalings) if scalings else None
    if hier is not None and (unsolvable := _unsolvable_reason(hier, scalings)):
        return {"status": STATUS_FLATTENING_REQUIRED, "reason": unsolvable}

    tolerances = []
    for settings in (None, RETRY_SOLVER):
        out, used = _score_fixed_at(view, measurement_df, hier, target, settings)
        tolerances.append(used)
        if out["status"] != STATUS_NON_FINITE:
            break
    return {**out, "tolerances": tolerances}


def _score_fixed_at(view, measurement_df, hier, target, settings) -> tuple[dict, dict]:
    """One attempt of :func:`score_problem` on its fixed ``view``, the solver at ``settings``
    (:func:`_solver_at`): the score or :data:`STATUS_NON_FINITE`, with the solver's settings.
    ``hier`` is ``view`` with its held-out scalings to solve (:func:`_with_scaling_rows`), if it
    has any."""
    import numpy as np
    from pypesto.C import FVAL
    from pypesto.C import RDATAS as PP_RDATAS

    from .engine import AmiciEngine
    from .fitting import pypesto_problem

    solved = None
    if hier is not None:
        # The blots' own scale factors, solved for THIS model at THIS point, then written into the
        # table as numbers — so the joint evaluation below is the same code path as for an example
        # that has none, and `nll`/`chi2` come off that one path either way.
        solved, used = _solve_held_out_scalings(hier, target=target, settings=settings)
        if solved is None:
            return {
                "status": STATUS_NON_FINITE,
                "reason": "the objective is not finite on the held-out experiments while "
                "solving the held-out scalings, at any solver setting in `tolerances` (the model "
                "could not be integrated there, or its likelihood diverged)",
            }, used
        view = view.replace(
            measurement_df=view.measurement_df.assign(
                **{
                    OBSERVABLE_PARAMETERS: _with_solved_scalings(
                        view.measurement_df[OBSERVABLE_PARAMETERS], solved
                    )
                }
            )
        )

    # AFTER the scalings branch, which rewrites the measurement table this build compiles from.
    pp = pypesto_problem(view, target(view))
    used = _solver_at(pp, settings)
    # Every parameter is fixed at the point (`_fix_at_point`): no free coordinates.
    ret = pp.objective(np.zeros(0), sensi_orders=(0,), return_dict=True)
    nll = float(ret[FVAL])
    if not np.isfinite(nll):
        return {
            "status": STATUS_NON_FINITE,
            "reason": "the objective is not finite on the held-out experiments at any solver "
            "setting in `tolerances` (the model could not be integrated there, or its "
            "likelihood diverged)",
        }, used
    res = AmiciEngine._res_from_rdatas(ret[PP_RDATAS])
    chi2 = float(sum(float(v) ** 2 for v in res)) if res else None

    out = {
        "status": STATUS_OK,
        "mode": MODE_FIXED,
        "nll": nll,
        "chi2": chi2,
        **_data_shape(measurement_df),
        "records": AmiciEngine._records_from_rdatas(view, pp.objective, ret[PP_RDATAS]),
    }
    if solved is not None:
        # The solved per-blot factors, recorded so a held-out score can be read back against the
        # scale it was computed on. Absent for a set with no curated scalings.
        out["held_out_scalings"] = solved
    return out, used


def _data_shape(measurement_df) -> dict[str, Any]:
    """``{n, n_experiments, observables}`` of a held-out table — the same three fields on both
    modes' payloads, so a consumer reads them from one place."""
    return {
        "n": int(len(measurement_df)),
        "n_experiments": int(measurement_df[EXPERIMENT_ID].nunique())
        if EXPERIMENT_ID in measurement_df.columns
        else None,
        "observables": sorted({str(v) for v in measurement_df[OBSERVABLE_ID]})
        if OBSERVABLE_ID in measurement_df.columns
        else [],
    }


def _reject_untransferable_table(
    held_out_df, published_df, view, *, system_differs: bool = False
) -> None:
    """Validate a transfer source against the FULL published training parameter table at setup.

    Refuse a new estimated mechanism parameter the published problem cannot use — a parameter the
    (patched) reference model itself defines, new observation-model parameters, and unused fixed
    rows are permitted — and a table identical to the
    published one in every value, bound, scale and estimate flag, unless ``system_differs`` says
    the set's condition table already makes it another system (new values of the published inputs
    under the published parameters, e.g. other cell types). This check cannot run against the
    shipped subset, which omits kinetics, or the candidate, whose rates may have different
    names. Candidate refits retain their own estimated values instead.
    """
    from . import reconcile as _reconcile

    manageable = {str(sym) for sym in _reconcile.observation_model_symbols(view)}
    model = getattr(view, "model", None)
    unmanageable = sorted(
        str(pid)
        for pid in held_out_df.index
        if pid not in published_df.index
        and str(pid) not in manageable
        and not (model is not None and model.has_entity_with_id(str(pid)))
        and as_bool(held_out_df.loc[pid, ESTIMATE])
    )
    if unmanageable:
        raise ValueError(
            f"the held-out parameter table estimates parameter(s) {', '.join(unmanageable)} "
            "that the training problem does not have, and that are not observation-model "
            "parameters of the held-out "
            "tables; the published model has no counterpart for them, so the refit cannot manage "
            "them"
        )
    if system_differs or list(held_out_df.index) != list(published_df.index):
        return
    for pid in held_out_df.index:
        if as_bool(held_out_df.loc[pid, ESTIMATE]) != as_bool(published_df.loc[pid, ESTIMATE]):
            return
        if PARAMETER_SCALE in held_out_df.columns and (
            str(held_out_df.loc[pid, PARAMETER_SCALE])
            != str(published_df.loc[pid, PARAMETER_SCALE])
        ):
            return
        for col in (NOMINAL_VALUE, LOWER_BOUND, UPPER_BOUND):
            if col not in held_out_df.columns:
                continue
            a, b = float(held_out_df.loc[pid, col]), float(published_df.loc[pid, col])
            if math.isnan(a) and math.isnan(b):
                continue
            if not math.isclose(a, b, rel_tol=1e-12):
                return
    raise ValueError(
        "the held-out parameter table is identical to the training one, so nothing would transfer; "
        "a held-out set ships a parameter table only when it describes a DIFFERENT system — drop "
        "the table to score at the fitted point instead"
    )


def transfer_view(problem, held_out: HeldOut, shipped_parameter_df):
    """The candidate's problem moved onto the held-out system as a new view, or the status saying
    why it cannot be: ``(view, None)`` or ``(None, {status, reason})``.

    The view shares the model and owns every table it changes, so the session's problem is never
    touched. These tables move:

    * the held-out MEASUREMENTS replace the training ones (a v1 set is refused,
      :data:`STATUS_V2_REQUIRED`);
    * the held-out CONDITION and EXPERIMENT tables replace the training ones, and the conditions
      must set the training table's targets — a target is a model input, so a new one is a
      different model;
    * the FIXED INPUTS that CHANGE between the systems are carried into the candidate's parameter
      table by name — a row fixed in both the held-out and the shipped training table
      (``shipped_parameter_df``) with a different value there, e.g. a population size.

    Every other held-out row is left alone, and the held-out table's ESTIMATED values are never
    used as the candidate's start. A required input the candidate has no fixed row to receive is
    :data:`STATUS_INPUT_MISSING` — a result about the model, not a plumbing failure. Nor is a
    held-out row's scale used, so none is required of it here (:func:`read_held_out`).
    """
    v1 = _v1_reason(held_out.measurement_df)
    if v1:
        return None, {"status": STATUS_V2_REQUIRED, "reason": v1}
    view = problem.replace(measurement_df=held_out.measurement_df)
    if held_out.condition_df is not None:
        if problem.condition_df is None:
            return None, {
                "status": STATUS_TABLE_MISMATCH,
                "reason": "the held-out set brings a condition table but the problem has "
                "none, so there is no set of inputs to line the two models up by",
            }
        mine = sorted(set(problem.condition_df[TARGET_ID].astype(str)))
        theirs = sorted(set(held_out.condition_df[TARGET_ID].astype(str)))
        if mine != theirs:
            return None, {
                "status": STATUS_TABLE_MISMATCH,
                "reason": f"the held-out conditions set {theirs}, the problem's {mine}; a "
                "condition target is a model input, so the two tables describe different "
                "models",
            }
        view.condition_df = held_out.condition_df.copy()
    if held_out.experiment_df is not None or held_out.condition_df is not None:
        view.experiment_df = (
            None if held_out.experiment_df is None else held_out.experiment_df.copy()
        )
    mismatch = _table_mismatch(view, view.measurement_df)
    if mismatch:
        return None, {"status": STATUS_TABLE_MISMATCH, "reason": mismatch}

    if held_out.parameter_df is not None:
        pdf, shipped = view.parameter_df, shipped_parameter_df
        missing = []
        for pid, row in held_out.parameter_df.iterrows():
            if as_bool(row[ESTIMATE]) or pid not in shipped.index:
                continue
            if as_bool(shipped.loc[pid, ESTIMATE]):
                continue
            value = float(row[NOMINAL_VALUE])
            if math.isclose(value, float(shipped.loc[pid, NOMINAL_VALUE]), rel_tol=1e-12):
                continue
            if pid not in pdf.index or as_bool(pdf.loc[pid, ESTIMATE]):
                missing.append(str(pid))
                continue
            pdf.loc[pid, NOMINAL_VALUE] = value
        if missing:
            return None, {
                "status": STATUS_INPUT_MISSING,
                "reason": f"the held-out system changes the fixed input(s) {', '.join(missing)}, "
                "which the model does not carry as fixed parameters of that "
                "name, so it cannot be moved to the held-out system",
            }
    return view, None


def refit_problem(
    problem,
    *,
    build_dir: str | Path,
    model_name: str,
    n_starts: int,
    units=None,
    reference=None,
    fit_engine=None,
    per_start_timeout: float | None = None,
) -> dict[str, Any]:
    """REFIT ``problem`` on its own measurements and report the optimum — the transfer score.

    ``problem`` is already the held-out problem, and its ``nominalValue``\\ s are the START point
    (the candidate's training optimum via :func:`transfer_view`; the published values
    for the reference). Every estimated row is refit and ``k`` counts exactly those, so it is
    the same ``k`` the training score uses. Nothing is written back.

    ``units`` (:attr:`HeldOut.units`) splits the table into the systems it describes, and each is
    refit ON ITS OWN from the same start point — the paper's protocol when it carried a model to
    several cell types or patients, and what keeps one system's optimum from being averaged with
    another's. Every refit, split or not, sees only the observables its rows measure: a sigma no
    row informs is not a parameter of that refit (:func:`_unit_view`), so units may differ in
    ``k``. The payload then SUMS ``nll``, ``n``, ``chi2`` and ``k`` over the units and carries
    every unit's own block under ``units``; a consumer wanting a BIC sums ``2·nll + k·ln n`` per
    unit rather than computing it from the totals. A row whose experiment is in no unit is a table
    error, and so is an empty ``units`` mapping.

    One implementation, both sides, on the server's own fitting path — Fides on AMICI
    sensitivities, start-0 seeded at the nominal point, whose objective is also taken as a
    candidate optimum (a start whose gradient fails at iteration 0 would otherwise lose a good
    point). The worker count is NOT an argument: both sides run on the server's own
    (``PETAB_MCP_FIT_N_WORKERS``). ``per_start_timeout`` is the cap the candidate's own fits ran
    on: its session's, which :func:`score_session` passes, else ``PETAB_MCP_FIT_PER_START_TIMEOUT``,
    the cap every session starts with. ``fit_engine`` only says where the starts run: the server's
    :class:`~petab_mcp.dask_engine.DaskEngine`, or local processes when ``None``.

    ``build_dir``/``model_name`` are the caller's build target, used as is only for a unit that
    compiles to the same module as ``reference`` (the problem that target was built for); every
    other unit is built beside it (:func:`_build_target`).

    Returns ``{status, mode, nll, k, n, chi2, n_experiments, observables, n_starts, n_converged,
    fitted, records, tolerances}`` (``units`` and per-unit ``fitted`` and ``tolerances`` when split;
    ``records`` as :func:`score_problem`'s, each unit's at its own optimum; ``tolerances`` as
    :func:`_refit_one`'s) or ``{status, reason}`` for :data:`STATUS_NO_DATA`,
    :data:`STATUS_TABLE_MISMATCH`, :data:`STATUS_FLATTENING_REQUIRED` or
    :data:`STATUS_NON_FINITE`, the last with ``tolerances``.
    """
    import copy

    measurement_df = problem.measurement_df
    if measurement_df is None or len(measurement_df) == 0:
        return {"status": STATUS_NO_DATA, "reason": "the held-out measurement table is empty"}
    mismatch = _table_mismatch(problem, measurement_df)
    if mismatch:
        return {"status": STATUS_TABLE_MISMATCH, "reason": mismatch}
    view = copy.copy(problem)
    view.parameter_df = problem.parameter_df.copy()
    unsupported = _unsupported_reason(view, view)
    if unsupported:
        return {"status": STATUS_FLATTENING_REQUIRED, "reason": unsupported}
    split = _refit_units(measurement_df, units)
    if isinstance(split, str):
        return {"status": STATUS_TABLE_MISMATCH, "reason": split}
    from .fitting import FIT_PER_START_TIMEOUT_S

    cap = FIT_PER_START_TIMEOUT_S if per_start_timeout is None else per_start_timeout

    if units is None:
        uview = _unit_view(view, measurement_df)
        target = _build_target(uview, reference, build_dir, model_name)
        return _refit_one(uview, target=target, n_starts=n_starts, fit_engine=fit_engine, cap=cap)
    per_unit: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    for unit, rows in split.items():
        uview = _unit_view(view, rows)
        target = _build_target(uview, reference, build_dir, model_name)
        out = _refit_one(uview, target=target, n_starts=n_starts, fit_engine=fit_engine, cap=cap)
        if out["status"] != STATUS_OK:
            return {
                **out,
                "reason": f"unit `{unit}`: {out['reason']}",
                "unit": unit,
                "mode": MODE_TRANSFER,
            }
        records.extend(out.pop("records"))
        per_unit[unit] = {k: v for k, v in out.items() if k not in ("status", "mode", "n_starts")}
    chi2s = [u["chi2"] for u in per_unit.values()]
    return {
        "status": STATUS_OK,
        "mode": MODE_TRANSFER,
        "nll": float(sum(u["nll"] for u in per_unit.values())),
        "k": int(sum(u["k"] for u in per_unit.values())),
        "chi2": float(sum(chi2s)) if all(c is not None for c in chi2s) else None,
        **_data_shape(measurement_df),
        "n_starts": int(n_starts),
        "n_converged": min(u["n_converged"] for u in per_unit.values()),
        "units": per_unit,
        "records": records,
    }


def _unit_view(view, rows):
    """``view`` on ``rows`` alone: the observables those rows measure, the experiments they were
    measured in, and the parameter rows petab's lint keeps for them — a sigma or scaling no row
    informs is not a parameter of the refit, and an experiment no row uses would only be compiled
    in. ``view``'s own tables are left untouched."""
    measured = set(rows[OBSERVABLE_ID].astype(str))
    uview = view.replace(
        measurement_df=rows.reset_index(drop=True),
        observable_df=view.observable_df.loc[
            [o for o in view.observable_df.index if str(o) in measured]
        ],
    )
    if view.experiment_df is not None:
        used = set(rows[EXPERIMENT_ID].astype(str))
        uview.experiment_df = view.experiment_df[
            view.experiment_df[EXPERIMENT_ID].astype(str).isin(used)
        ].reset_index(drop=True)
    uview.parameter_df = _without_extraneous(uview)
    return uview


def _refit_units(measurement_df, units):
    """The held-out table split by ``units`` (``{experimentId: unitId}``) into one table per
    unit, in unit order; the whole table under ``None`` when there are no units; a reason when a
    row's experiment is in no unit — an empty mapping maps none."""
    if units is None:
        return {None: measurement_df}
    unit_of = (
        measurement_df[EXPERIMENT_ID].astype(str).map({str(k): str(v) for k, v in units.items()})
    )
    unmapped = sorted(set(measurement_df[EXPERIMENT_ID].astype(str)[unit_of.isna()]))
    if unmapped:
        return (
            f"held-out experiment(s) {unmapped} belong to no refit unit ({HELD_OUT_UNITS}); "
            "every measured experiment must be in exactly one system"
        )
    return {unit: rows for unit, rows in measurement_df.groupby(unit_of, sort=True)}


def _refit_one(
    view, *, target: dict[str, str], n_starts: int, fit_engine, cap: float
) -> dict[str, Any]:
    """One system's multistart refit — :func:`refit_problem` for a table that is one unit.

    The optimum is simulated again for its records, with the sensitivities the optimizer scored it
    with (none for the start point, which is scored without): they enter the solver's error
    control, so a simulation without them takes other steps and can fail where the optimizer's
    succeeded. Where it is not finite it is simulated again at :data:`RETRY_SOLVER`, and only one
    that fails there too is :data:`STATUS_NON_FINITE`, never scored on the optimizer's value alone.
    ``tolerances`` lists the solver settings of the fit and of each simulation of the optimum."""
    import logging

    import numpy as np
    import pypesto.optimize
    from amici.sim.sundials import simulation_status_to_str
    from pypesto.C import FVAL
    from pypesto.C import RDATAS as PP_RDATAS

    from .engine import AmiciEngine, _ensure_swig_on_path
    from .fitting import (
        _fides_maxtime_options,
        _fit_engine,
        _fitted_values,
        problem_x_full_from_nominal,
        pypesto_problem,
    )

    measurement_df = view.measurement_df
    _ensure_swig_on_path()
    pp = pypesto_problem(view, target)
    tolerances = [_solver_at(pp, None)]
    x_start = np.asarray(problem_x_full_from_nominal(pp, view.parameter_df), dtype=float)
    pp.set_x_guesses(x_start[None, :])
    optimizer = pypesto.optimize.FidesOptimizer(
        verbose=logging.ERROR, options=_fides_maxtime_options(cap)
    )
    result = pypesto.optimize.minimize(
        pp,
        optimizer=optimizer,
        n_starts=int(n_starts),
        engine=_fit_engine(int(n_starts), cap, fit_engine),
        progress_bar=False,
    )

    finite = [
        r
        for r in result.optimize_result.list
        if r.get("x") is not None and r.get("fval") is not None and math.isfinite(float(r["fval"]))
    ]
    fvals = [float(r["fval"]) for r in finite]
    best = min(finite, key=lambda r: float(r["fval"])) if finite else None
    nll = float(best["fval"]) if best is not None else math.inf
    x_best = None if best is None else np.asarray(best["x"], dtype=float)
    orders = (0, 1)
    x_red_start = pp.get_reduced_vector(x_start)
    fval_start = float(pp.objective(x_red_start))
    if math.isfinite(fval_start) and fval_start < nll:
        nll, x_best, orders = fval_start, x_start, (0,)
    if not math.isfinite(nll):
        return {
            "status": STATUS_NON_FINITE,
            "reason": "no multistart produced a finite optimum on the held-out system and the "
            "start point has none either (the model could not be integrated there, "
            "or its likelihood diverged)",
            "tolerances": tolerances,
        }
    ret = pp.objective(pp.get_reduced_vector(x_best), sensi_orders=orders, return_dict=True)
    if not math.isfinite(float(ret[FVAL])):
        tolerances.append(_solver_at(pp, RETRY_SOLVER))
        ret = pp.objective(pp.get_reduced_vector(x_best), sensi_orders=orders, return_dict=True)
    if not math.isfinite(float(ret[FVAL])):
        failed = [
            f"`{rd.id}` ({simulation_status_to_str(rd.status)} at t={float(rd.t_last):g})"
            for rd in ret[PP_RDATAS]
            if rd.status != 0
        ]
        where = f"fails in {', '.join(failed)}" if failed else "has no finite likelihood"
        return {
            "status": STATUS_NON_FINITE,
            "reason": f"the refit's optimum (nll {nll:.6g} to the optimizer) {where} when "
            "simulated again, at any solver setting in `tolerances`, so nothing reproduces that "
            "score",
            "tolerances": tolerances,
        }
    res = AmiciEngine._res_from_rdatas(ret[PP_RDATAS])
    k = int(view.n_estimated)
    fitted = _fitted_values(
        pp.x_names, x_best, getattr(pp, "x_free_indices", None), view.parameter_df
    )
    # The records' noise is evaluated off the table, so it must hold the optimum, not the start.
    at_best = view.parameter_df.copy()
    at_best.loc[list(fitted), NOMINAL_VALUE] = list(fitted.values())
    return {
        "status": STATUS_OK,
        "mode": MODE_TRANSFER,
        "nll": float(ret[FVAL]),
        "k": k,
        "chi2": float(sum(float(v) ** 2 for v in res)) if res else None,
        **_data_shape(measurement_df),
        "n_starts": int(n_starts),
        "n_converged": int(sum(1 for v in fvals if v <= nll + 1e-3)),
        "fitted": fitted,
        "records": AmiciEngine._records_from_rdatas(
            view.replace(parameter_df=at_best), pp.objective, ret[PP_RDATAS]
        ),
        "tolerances": tolerances,
    }


def score_session(
    session, engine, held_out: HeldOut, n_starts: int | None = None
) -> dict[str, Any]:
    """The session's CURRENT model against ``held_out``, in the set's own mode.

    Fixed-θ: :func:`score_problem` at the parameter table's ``nominalValue``\\ s, which is where
    every fit writes its optimum back — so this scores exactly the model the caller is about to
    score on the training data. Transfer: :func:`transfer_view` then :func:`refit_problem`, with
    the session's own per-start cap and its default multistart when ``n_starts`` is ``None``.

    Held under ``session.lock`` so the model and the table are one snapshot. The build target is
    the session's own (:meth:`session.PetabSession.module_hash`), so a held-out view that compiles
    to the training module reuses it; one whose design differs — every held-out set that brings
    experiments the training problem has no events for — is built beside it (:func:`_build_target`),
    bounded, once per session, after the agent has finished.

    The per-point ``records`` are not returned: the payload, records included, is written to the
    HEAD version's :data:`provenance.VALIDATION_SIMULATIONS`, whose path the reply carries as
    ``records_file``. A held-out set can run to thousands of points, and the file is where a
    harness archiving the version finds them. A session with nothing committed has no version to
    store them in, and its reply has no ``records_file``.
    """
    with session.lock:
        out = _score_current(session, engine, held_out, n_starts)
        records = out.pop("records", [])
        head = session.provenance.current_version
        if head >= 0:
            path = session.provenance.write_validation_simulation(head, {**out, "records": records})
            out["records_file"] = str(path)
        return out


def _score_current(session, engine, held_out: HeldOut, n_starts: int | None) -> dict[str, Any]:
    """:func:`score_session`'s score, records included, under the caller's ``session.lock``."""
    kwargs = engine.pypesto_importer_kwargs(session.module_hash())
    build = {"build_dir": kwargs["output_folder"], "model_name": kwargs["model_name"]}
    if held_out.mode == MODE_FIXED:
        return score_problem(
            session.problem,
            held_out.measurement_df,
            condition_df=held_out.condition_df,
            experiment_df=held_out.experiment_df,
            **build,
        )
    view, failed = transfer_view(session.problem, held_out, session.shipped_parameter_df)
    if failed:
        return {**failed, "mode": MODE_TRANSFER}
    starts = session.auto_fit_starts if n_starts is None else int(n_starts)
    return refit_problem(
        view,
        n_starts=starts,
        units=held_out.units,
        reference=session.problem,
        fit_engine=engine.fit_engine,
        per_start_timeout=session.fit_per_start_timeout,
        **build,
    )


def read_held_out(measurements_path: str | Path, training_parameter_df=None) -> HeldOut:
    """Load a held-out set from its measurement table and the optional tables beside it.

    ``measurements_path`` is the held-out measurement TSV; a ``conditions.tsv`` /
    ``experiments.tsv`` / ``parameters.tsv`` in the same directory are the set's own condition,
    experiment and parameter tables (:data:`HELD_OUT_CONDITIONS`, :data:`HELD_OUT_EXPERIMENTS`,
    :data:`HELD_OUT_PARAMETERS`), a ``units.tsv`` the systems a transfer set is refit on
    (:data:`HELD_OUT_UNITS`). Read with PEtab's own readers, so the server and whoever wrote the
    set parse the files identically.

    PEtab v2 only: a v1 set (its measurements name ``simulationConditionId``, or its condition
    table is v1's wide one) is refused with ``ValueError``, saying how to convert it
    (:data:`STATUS_V2_REQUIRED`).

    A parameter row's scale is not v2's to state (see :mod:`petab_mcp.problem`): a v2 table states
    it only in libpetab v1's ``parameterScale`` column, and a row without one has the TRAINING
    row's scale, not ``lin`` — a log-scaled rate refit linearly starts nearly every multistart in
    the top decade of its box. Given ``training_parameter_df``, such a row takes its scale by id,
    and one the training table does not have is refused (``ValueError``); without it the cell
    stays blank. A caller that refits on this table passes its training table; the
    server passes none, since its transfer refit estimates on the candidate's table
    (:func:`transfer_view`) and a zero-shot problem ships without the kinetics to look up.
    """
    from petab import v2

    path = Path(measurements_path)
    cond = path.with_name(HELD_OUT_CONDITIONS)
    exps = path.with_name(HELD_OUT_EXPERIMENTS)
    pars = path.with_name(HELD_OUT_PARAMETERS)
    units = path.with_name(HELD_OUT_UNITS)
    measurement_df = read_measurements(path)
    v1 = _v1_reason(measurement_df)
    if v1:
        raise ValueError(f"{path}: {v1}")
    condition_df = v2.get_condition_df(str(cond)) if cond.is_file() else None
    if condition_df is not None and TARGET_ID not in condition_df.columns:
        raise ValueError(
            f"{cond}: a PEtab v1 condition table (one column per target, no {TARGET_ID}); convert "
            "the set with libpetab's petab1to2, together with the training problem"
        )
    return HeldOut(
        measurement_df=measurement_df,
        condition_df=condition_df,
        parameter_df=_read_parameters(pars, training_parameter_df) if pars.is_file() else None,
        units=read_units(units) if units.is_file() else None,
        experiment_df=v2.get_experiment_df(str(exps)) if exps.is_file() else None,
    )


def _read_parameters(path: Path, training_parameter_df):
    """A held-out parameter table in the server's conventions
    (:func:`~petab_mcp.problem.normalize_parameter_df`), but for a row without a
    ``parameterScale``: the training row's, or blank (see :func:`read_held_out`)."""
    import numpy as np
    from petab import v2

    from .problem import normalize_parameter_df, refuse_priors

    raw = v2.get_parameter_df(str(path))
    refuse_priors(raw, path)
    df = normalize_parameter_df(raw)
    stated = raw[PARAMETER_SCALE] if PARAMETER_SCALE in raw.columns else None
    unstated = [
        pid
        for pid in df.index
        if stated is None or not (isinstance(stated[pid], str) and stated[pid].strip())
    ]
    df.loc[unstated, PARAMETER_SCALE] = np.nan
    if training_parameter_df is None or not unstated:
        return df
    unknown = sorted(str(pid) for pid in unstated if pid not in training_parameter_df.index)
    if unknown:
        raise ValueError(
            f"{path}: parameter(s) {unknown} state no {PARAMETER_SCALE} and are not in the "
            "training table, whose scale a row without one takes; state it in the "
            f"{PARAMETER_SCALE} column"
        )
    df.loc[unstated, PARAMETER_SCALE] = training_parameter_df.loc[unstated, PARAMETER_SCALE].values
    return df


def read_units(path: str | Path) -> dict[str, str]:
    """``{experimentId: unitId}`` from a :data:`HELD_OUT_UNITS` table. An experiment belongs to
    exactly one unit, so a repeated id or a blank cell is refused rather than letting the last row
    win, and a v1 table keyed by ``conditionId`` is refused like a v1 set."""
    import pandas as pd

    table = pd.read_csv(path, sep="\t", dtype=str)
    key = EXPERIMENT_ID
    if key not in table.columns:
        raise ValueError(
            f"{path}: units are keyed by {EXPERIMENT_ID}; a v1 set's {CONDITION_ID} keys are not "
            "read (convert the set with libpetab's petab1to2, together with the training problem)"
        )
    if table[[key, "unitId"]].isna().any().any():
        raise ValueError(f"{path}: every row needs a {key} and a unitId")
    dupes = sorted(table[key][table[key].duplicated()])
    if dupes:
        raise ValueError(
            f"{path}: {key} value(s) {dupes} are listed in more than one unit; each "
            "belongs to exactly one"
        )
    return dict(zip(table[key], table["unitId"]))


def read_measurements(path: str | Path):
    """Load a held-out PEtab measurement table from ``path``.

    A thin, single-place reader so the server and its caller parse the file identically (PEtab's
    own TSV conventions, not ``pd.read_csv`` defaults spelled out twice).
    """
    from petab import v2

    return v2.get_measurement_df(str(path))
