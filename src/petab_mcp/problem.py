"""The PEtab v2 problem a session works on: its SBML model and its tables, as DataFrames.

``petab.v2.Problem`` is the EXCHANGE format — what libpetab lints, AMICI imports and pyPESTO
estimates — and :meth:`WorkingProblem.to_petab` builds one on demand. It is not what the server
edits. Its table views are rebuilt from pydantic objects on every access, so
``problem.parameter_df.loc[p, c] = v`` writes into a temporary and is silently lost; they come
back with ``estimate`` as the strings ``"true"``/``"false"`` and override cells re-printed by
sympy (``0.100000000000000``); and every table read from a file gains an ``index`` column. The
server reads and writes its tables thousands of times per session and fingerprints their exact text,
so it holds them as plain DataFrames — the shape petab v1's ``Problem`` had — and crosses into
libpetab's object model only at :meth:`WorkingProblem.to_petab`.

The tables follow the PEtab v2 schema, with three conventions every consumer may rely on:

* ``parameter_df`` is indexed by ``parameterId``, ``estimate`` is a bool, and
  :data:`PARAMETER_SCALE` is always a column;
* ``measurement_df.experimentId`` is always a string, ``""`` for a measurement simulated without
  an experiment. Not NaN, which is how the file spells it: the server groups and SQL-joins on this
  column everywhere, a NaN key silently drops its rows from a ``groupby`` and never equals itself
  in a join, and "no experiment" is the commonest case there is (every problem without
  conditions);
* priors are not carried. The objective is the likelihood the complexity criterion scores, so a
  prior has nowhere to act. A problem whose table states one is refused as it loads
  (:func:`refuse_priors`): served without the prior, it would be fit to another objective than
  the one it states. Empty prior columns are dropped.

They are enforced when a problem is built and whenever ``parameter_df`` is assigned. The observable
and measurement tables are read-only — a view with other ones is a new problem
(:meth:`WorkingProblem.replace`) — and the observable table always carries ``noiseDistribution``
and its two placeholder columns, ``""`` where there are none.

The estimation scale is the server's: v2 dropped ``parameterScale``, so the parameter table
carries libpetab v1's column as an extension, which is what pyPESTO's importer takes as its
``parameter_scales``. Missing or blank reads as ``lin``.

A PEtab v1 problem is upgraded on load by libpetab's ``petab1to2`` (:func:`_from_v1`), with its
lint off: a blinded problem ships its model unwritten -- an empty or partial SBML whose
observables name readouts the agent defines -- so it fails v1 lint until the agent writes it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from petab import v2
from petab.v1.C import LIN, LOG, PARAMETER_SCALE

# Re-exported: the server's modules take these from here.
from petab.v1.C import LOG10  # noqa: F401
from petab.v1.C import PARAMETER_SCALES as SCALES  # noqa: F401
from petab.v1.parameters import scale, unscale  # noqa: F401
from petab.v2.C import (
    CONDITION_ID,
    ESTIMATE,
    EXPERIMENT_ID,
    LOWER_BOUND,
    NOISE_DISTRIBUTION,
    NOISE_PLACEHOLDERS,
    NOMINAL_VALUE,
    NORMAL,
    OBSERVABLE_ID,
    OBSERVABLE_PLACEHOLDERS,
    PARAMETER_ID,
    PARAMETER_SEPARATOR,
    PRIOR_DISTRIBUTION,
    PRIOR_PARAMETERS,
    TARGET_ID,
    TARGET_VALUE,
    TIME,
    TIME_PREEQUILIBRATION,
    UPPER_BOUND,
)
from petab.v2.math import sympify_petab
from petab.v2.models.sbml_model import SbmlModel

#: Noise distributions whose residual lives in log space; every other one is linear.
_LOG_DISTRIBUTIONS = ("log-normal", "log-laplace")

#: A v1 measurement table's simulation keys, by which a predicate that accepts a table of either
#: version tells a v1 one apart.
V1_SIMULATION_CONDITION_ID = "simulationConditionId"
V1_PREEQUILIBRATION_CONDITION_ID = "preequilibrationConditionId"

#: The columns a parameter table states an objective prior in, v2's and v1's (see the module
#: docstring).
_PRIOR_COLUMNS = (
    PRIOR_DISTRIBUTION,
    PRIOR_PARAMETERS,
    "objectivePriorType",
    "objectivePriorParameters",
)
#: v1's start-point priors, which have no place here either: the server draws its own starts.
_V1_INITIALIZATION_PRIOR_COLUMNS = ("initializationPriorType", "initializationPriorParameters")


def observable_transformation(observable_df, obs_id) -> str:
    """``"log"`` for an observable whose noise distribution is a log one, else ``"lin"`` — the
    coordinate its residuals and noise floor are additive in.

    PEtab v2 folded v1's ``observableTransformation`` into ``noiseDistribution`` and has no log10
    distribution (a v1 log10 observable is upgraded to an exactly equivalent ``log`` one, see
    :func:`_from_v1`). A blank, absent or unrecognised cell, and an unknown observable,
    read as linear rather than raising: every caller is a residual or a noise yardstick, and a
    raise there loses the point instead of the transformation.
    """
    try:
        if observable_df is None or obs_id not in observable_df.index:
            return LIN
        value = observable_df.loc[obs_id].get(NOISE_DISTRIBUTION)
    except Exception:  # noqa: BLE001 - a duplicate/absent index must not cost the residual
        return LIN
    return LOG if isinstance(value, str) and value.strip().lower() in _LOG_DISTRIBUTIONS else LIN


def split_overrides(cell) -> list[float | str]:
    """The overrides in an ``observableParameters`` or ``noiseParameters`` cell, in the order they
    fill the placeholders: a number, which v2 lets a cell write as an expression (``1/2``), or the
    text of anything else, a parameter id."""
    if not isinstance(cell, str):
        return [] if pd.isna(cell) else [float(cell)]
    if not cell.strip():
        return []
    return [_override(text.strip()) for text in cell.split(PARAMETER_SEPARATOR)]


def _override(text: str) -> float | str:
    try:
        return float(text)
    except ValueError:
        if text.isidentifier():
            return text
    value = sympify_petab(text)
    return float(value) if value.is_number else text


def as_bool(value) -> bool:
    """A parameter table's ``estimate`` cell as a bool: v2's ``true``/``false``, v1's 0/1, or
    already a bool. Anything else raises — guessing an estimated set is never harmless."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0"):
        return value.strip().lower() in ("true", "1")
    raise ValueError(f"cannot read estimate value {value!r} as true/false")


def refuse_priors(df: pd.DataFrame | None, source) -> None:
    """Raise if ``df``, a v1 or v2 parameter table read from ``source``, gives a parameter an
    objective prior (see the module docstring)."""
    columns = [c for c in _PRIOR_COLUMNS if df is not None and c in df.columns]
    if not columns:
        return
    cells = df[columns]
    defined = (cells.notna() & cells.astype(str).apply(lambda s: s.str.strip().ne(""))).any(axis=1)
    if not defined.any():
        return
    ids = (df[PARAMETER_ID] if PARAMETER_ID in df.columns else df.index).to_numpy()
    raise ValueError(
        f"the parameter table of {source} gives {', '.join(map(str, ids[defined.to_numpy()]))} a "
        "prior. The objective is the likelihood the complexity criterion scores, so a problem with "
        f"priors is not served: remove the prior columns ({', '.join(columns)}) before serving "
        "the problem."
    )


def normalize_parameter_df(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` in this module's conventions: indexed by ``parameterId``, ``estimate`` bool,
    :data:`PARAMETER_SCALE` present, no prior columns and no stray ``index`` column. Returns a new
    frame; idempotent, so anything that reads a parameter table from disk passes it through. The
    prior columns it drops hold no prior: a table that states one is refused where it is read
    (:func:`refuse_priors`)."""
    df = df.copy()
    if df.index.name != PARAMETER_ID:
        if PARAMETER_ID in df.columns:
            df = df.set_index(PARAMETER_ID)
        df.index.name = PARAMETER_ID
    df = df.drop(
        columns=[*_PRIOR_COLUMNS, *_V1_INITIALIZATION_PRIOR_COLUMNS, "index"], errors="ignore"
    )
    # Explicit dtypes, because pandas 3 refuses to write a value of another dtype into a column:
    # a table whose bounds are all integers reads as int64 and would refuse the first fitted
    # value, and an EMPTY estimate column would come out float64 and refuse every bool.
    for col in (LOWER_BOUND, UPPER_BOUND, NOMINAL_VALUE):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    if ESTIMATE in df.columns:
        df[ESTIMATE] = pd.Series([as_bool(v) for v in df[ESTIMATE]], index=df.index, dtype=bool)
    if PARAMETER_SCALE in df.columns:
        df[PARAMETER_SCALE] = df[PARAMETER_SCALE].fillna(LIN).astype(str)
    else:
        df[PARAMETER_SCALE] = LIN
    return df


def normalize_observable_df(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """``df`` indexed by ``observableId``, with ``noiseDistribution`` filled (``normal``, v2's
    default) and the two placeholder columns strings, ``""`` for none. Returns a new frame."""
    if df is None:
        return None
    df = df.drop(columns=["index"], errors="ignore")
    if df.index.name != OBSERVABLE_ID and OBSERVABLE_ID in df.columns:
        df = df.set_index(OBSERVABLE_ID)
    dist = df[NOISE_DISTRIBUTION] if NOISE_DISTRIBUTION in df.columns else None
    df[NOISE_DISTRIBUTION] = (
        NORMAL if dist is None else [v if isinstance(v, str) and v else NORMAL for v in dist]
    )
    for col in (OBSERVABLE_PLACEHOLDERS, NOISE_PLACEHOLDERS):
        cells = df[col] if col in df.columns else pd.Series("", index=df.index)
        df[col] = [v if isinstance(v, str) else "" for v in cells]
    return df


def normalize_measurement_df(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """``df`` with ``experimentId`` a string column, ``""`` where a measurement has no experiment
    (see the module docstring). Returns a new frame."""
    if df is None:
        return None
    df = df.drop(columns=["index"], errors="ignore")
    exp = df[EXPERIMENT_ID] if EXPERIMENT_ID in df.columns else pd.Series("", index=df.index)
    df[EXPERIMENT_ID] = [v if isinstance(v, str) else "" for v in exp]
    return df


class WorkingProblem:
    """The model plus the PEtab v2 tables. The design tables are fixed for the life of a session;
    the model and ``parameter_df`` are what edits change."""

    def __init__(
        self,
        *,
        model: SbmlModel | None = None,
        parameter_df: pd.DataFrame | None = None,
        observable_df: pd.DataFrame | None = None,
        measurement_df: pd.DataFrame | None = None,
        condition_df: pd.DataFrame | None = None,
        experiment_df: pd.DataFrame | None = None,
        mapping_df: pd.DataFrame | None = None,
    ) -> None:
        self.model = model
        self.parameter_df = (
            parameter_df if parameter_df is not None else pd.DataFrame(columns=[PARAMETER_ID])
        )
        self._observable_df = normalize_observable_df(observable_df)
        self._measurement_df = normalize_measurement_df(measurement_df)
        self.condition_df = condition_df
        self.experiment_df = experiment_df
        self.mapping_df = mapping_df

    @property
    def parameter_df(self) -> pd.DataFrame:
        """The parameter table — the stored frame itself, so ``.loc`` writes land."""
        return self._parameter_df

    @parameter_df.setter
    def parameter_df(self, df: pd.DataFrame) -> None:
        self._parameter_df = normalize_parameter_df(df)

    observable_df = property(lambda self: self._observable_df)
    measurement_df = property(lambda self: self._measurement_df)

    def replace(self, **tables) -> WorkingProblem:
        """A new problem with ``tables`` (keyword per table, e.g. ``measurement_df=``) in place of
        this one's: the model is shared, every table not given is carried over."""
        current = {
            name: getattr(self, name)
            for name in (
                "parameter_df",
                "observable_df",
                "measurement_df",
                "condition_df",
                "experiment_df",
                "mapping_df",
            )
        }
        return WorkingProblem(model=self.model, **{**current, **tables})

    # -- parameter vector ------------------------------------------------------
    @property
    def x_ids(self) -> list[str]:
        return [str(p) for p in self.parameter_df.index]

    @property
    def x_free_ids(self) -> list[str]:
        if ESTIMATE not in self.parameter_df.columns:
            return []
        return [str(p) for p, est in self.parameter_df[ESTIMATE].items() if est]

    @property
    def n_estimated(self) -> int:
        return len(self.x_free_ids)

    # -- loading -----------------------------------------------------------------
    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> WorkingProblem:
        """Load a PEtab problem; a v1 problem is upgraded (see the module docstring)."""
        from petab.versions import get_major_version

        yaml_path = Path(yaml_path)
        config = v2.load_yaml(str(yaml_path))
        if get_major_version(config) == 1:
            return _from_v1(yaml_path)
        return _from_v2(yaml_path, config)

    # -- what a compiled model depends on ----------------------------------------------
    def module_fingerprint(self) -> str:
        """A short hash of everything AMICI's v2 import compiles a model FROM, so two problems
        share a compiled module exactly when it describes both.

        Not the SBML alone, as under v1: the import encodes every experiment and condition as
        events behind an indicator parameter, adds each override id of the measurement table as a
        model parameter, and compiles every parameter the table does not estimate as a constant
        (so a newly estimated one would have no sensitivity). Measurement VALUES and times, and
        every parameter value, are set per simulation and stay out of it.
        """
        import hashlib

        def text(df, columns=None):
            if df is None:
                return ""
            if columns is None:
                return df.sort_index(axis=1).to_csv(sep="\t")
            # The distinct combinations only, so two views over different rows of one design share
            # a module.
            df = df[[c for c in columns if c in df.columns]].astype(str).drop_duplicates()
            return df.sort_values(list(df.columns)).to_csv(sep="\t", index=False)

        parts = [
            self.model.to_sbml_str() if self.model is not None else "",
            ",".join(sorted(self.x_free_ids)),
            text(self.observable_df),
            text(
                self.measurement_df,
                [OBSERVABLE_ID, EXPERIMENT_ID, "observableParameters", "noiseParameters"],
            ),
            text(self.condition_df),
            text(self.experiment_df),
            text(self.mapping_df),
        ]
        return hashlib.sha256("\n\0".join(parts).encode("utf-8")).hexdigest()[:16]

    # -- the exchange format ---------------------------------------------------------
    def to_petab(self) -> v2.Problem:
        """This problem as a ``petab.v2.Problem`` — for libpetab's lint, AMICI and pyPESTO — built
        afresh on every call, with the model shared rather than copied."""
        return v2.Problem(
            models=[self.model] if self.model is not None else [],
            parameter_tables=[v2.ParameterTable.from_df(self.parameter_df)],
            observable_tables=[v2.ObservableTable.from_df(self.observable_df)],
            # Indexed by a column, which `from_df`'s `reset_index` gives back; a RangeIndex would
            # come back as an `index` field on every measurement.
            measurement_tables=[
                v2.MeasurementTable.from_df(
                    None
                    if self.measurement_df is None
                    else self.measurement_df.set_index(OBSERVABLE_ID)
                )
            ],
            condition_tables=[v2.ConditionTable.from_df(self.condition_df)],
            experiment_tables=[v2.ExperimentTable.from_df(self.experiment_df)],
            mapping_tables=[v2.MappingTable.from_df(self.mapping_df)],
        )


# -- v2 ------------------------------------------------------------------------------------
def _read_tables(paths, base: Path, reader) -> pd.DataFrame | None:
    """The concatenated tables, or ``None`` where there are none or all are empty."""
    frames = [df for df in (reader(str(base / p)) for p in paths or []) if len(df)]
    if not frames:
        return None
    return (
        frames[0]
        if len(frames) == 1
        else pd.concat(frames, ignore_index=all(df.index.name is None for df in frames))
    )


def _from_v2(yaml_path: Path, config: dict, *, upgraded: bool = False) -> WorkingProblem:
    """A v2 problem, read as the files have it. The YAML is validated by libpetab's own config
    model, which also resolves the file list; a model file may be SBML or Antimony.

    A table that states a prior is refused (:func:`refuse_priors`), unless the problem was
    ``upgraded`` by :func:`_from_v1`, which judged the v1 table: ``petab1to2`` gives every
    parameter of a table with a prior column a uniform prior over its bounds, v2's default for a
    parameter without one."""
    base = yaml_path.parent
    cfg = v2.ProblemConfig(**config, base_path=base, filepath=yaml_path)
    if len(cfg.model_files or {}) > 1:
        raise ValueError("only single-model PEtab problems are supported")
    model = None
    for model_id, info in (cfg.model_files or {}).items():
        # `antimony` is no PEtab language but the server's canonical model form.
        if info.language == "antimony":
            model = SbmlModel.from_antimony(base / info.location, model_id=model_id)
        elif info.language == "sbml":
            model = SbmlModel.from_file(base / info.location, model_id=model_id)
        else:
            raise ValueError(f"only SBML and Antimony models are supported, not {info.language!r}")
        model.rel_path = info.location
    parameter_df = _read_tables(cfg.parameter_files, base, v2.get_parameter_df)
    if not upgraded:
        refuse_priors(parameter_df, yaml_path)
    observable_df = _read_tables(cfg.observable_files, base, v2.get_observable_df)
    return WorkingProblem(
        model=model,
        parameter_df=parameter_df,
        observable_df=observable_df,
        measurement_df=_read_tables(cfg.measurement_files, base, v2.get_measurement_df),
        condition_df=_read_tables(cfg.condition_files, base, v2.get_condition_df),
        experiment_df=_read_tables(cfg.experiment_files, base, v2.get_experiment_df),
        mapping_df=_read_tables(cfg.mapping_files, base, v2.get_mapping_df),
    )


# -- v1 ------------------------------------------------------------------------------------
def _from_v1(yaml_path: Path) -> WorkingProblem:
    """A v1 problem, upgraded by libpetab's ``petab1to2`` and read back like any v2 problem.

    Unlinted (``validate=False``, PEtab-dev/libpetab-python#534): ``petab1to2`` otherwise refuses a
    problem that fails v1 lint, which is every blinded problem as shipped (its observables
    name ``readout_*`` symbols the agent's model has yet to define), so the server could start on
    none of them. The likelihood is libpetab's to keep: it maps v1's log10-normal onto log-normal
    with the noise rescaled by ln(10) (#535, the fix for #529). This function applied that factor
    itself before #535, and would now apply it twice -- 64.7 nats on one problem's state.

    One correction remains: ``petab1to2`` drops ``parameterScale``, which the server estimates on.
    """
    import tempfile

    from petab import v1
    from petab.v2.petab1to2 import petab1to2

    old = v1.Problem.from_yaml(str(yaml_path))
    refuse_priors(old.parameter_df, yaml_path)
    with tempfile.TemporaryDirectory() as tmp:
        petab1to2(yaml_path, tmp, validate=False)
        converted = Path(tmp) / yaml_path.name
        new = _from_v2(converted, v2.load_yaml(str(converted)), upgraded=True)
    new.parameter_df = new.parameter_df.assign(
        **{PARAMETER_SCALE: old.parameter_df[PARAMETER_SCALE]}
    )
    return new


def placeholders(observable_df, obs_id, kind: str) -> list[str]:
    """The placeholders observable ``obs_id`` DECLARES for its ``kind`` (``"observable"`` or
    ``"noise"``) formula, in the order the measurement table's overrides fill them."""
    column = OBSERVABLE_PLACEHOLDERS if kind == "observable" else NOISE_PLACEHOLDERS
    try:
        cell = observable_df.loc[obs_id, column]
    except (KeyError, AttributeError):
        return []
    if not isinstance(cell, str):
        return []
    return [p.strip() for p in cell.split(PARAMETER_SEPARATOR) if p.strip()]


def experiment_inputs(problem) -> pd.DataFrame | None:
    """The condition targets that hold ONE value while each experiment is SIMULATED, wide: one
    row per experiment id, one column per target, the ``targetValue`` (NaN where the experiment
    never sets that target, or a later period changes it).

    The value is the one in effect after the pre-equilibration period and the first simulated
    period have applied their conditions — v2 changes persist, so a target only the
    pre-equilibration sets still holds afterwards, and one the simulated period sets wins. A
    target a later period sets to another value has no single value: an analysis keyed on "the
    dose of this series" would credit the response after the switch to the dose before it. For
    an upgraded v1 problem, with one simulated period, this is the simulation condition's row.
    ``None`` when there is no experiment or condition table.
    """
    edf, cdf = problem.experiment_df, problem.condition_df
    if edf is None or cdf is None or not len(edf) or not len(cdf):
        return None
    changes = {
        str(cid): dict(zip(sub[TARGET_ID], sub[TARGET_VALUE]))
        for cid, sub in cdf.groupby(CONDITION_ID, sort=False)
    }
    rows: dict[str, dict[str, Any]] = {}
    for eid, periods in edf.groupby(EXPERIMENT_ID, sort=False):
        times = sorted(float(t) for t in periods[TIME].unique())
        start = min((t for t in times if t != TIME_PREEQUILIBRATION), default=np.inf)
        applied: dict[str, Any] = {}
        switched: set[str] = set()
        for t in times:
            for cid in periods.loc[periods[TIME] == t, CONDITION_ID].dropna():
                for target, value in changes.get(str(cid), {}).items():
                    if t > start and applied.get(target) != value:
                        switched.add(target)
                    applied[target] = value
        rows[str(eid)] = {k: v for k, v in applied.items() if k not in switched}
    return pd.DataFrame.from_dict(rows, orient="index")


def later_changes(problem) -> dict[str, list[tuple[str, float]]]:
    """Per condition target, the periods after an experiment's first (``(experimentId, time)``)
    that set it to a value other than the one in effect. The first period is the earliest, the
    pre-equilibration one where there is one: the PEtab v2 import sets its targets as initial
    assignments and every later period's as events, which re-run no initial assignment."""
    edf, cdf = problem.experiment_df, problem.condition_df
    if edf is None or cdf is None or not len(edf) or not len(cdf):
        return {}
    changes = {
        str(cid): dict(zip(sub[TARGET_ID], sub[TARGET_VALUE]))
        for cid, sub in cdf.groupby(CONDITION_ID, sort=False)
    }
    out: dict[str, list[tuple[str, float]]] = {}
    for eid, periods in edf.groupby(EXPERIMENT_ID, sort=False):
        applied: dict[str, Any] = {}
        for i, t in enumerate(sorted(float(t) for t in periods[TIME].unique())):
            for cid in periods.loc[periods[TIME] == t, CONDITION_ID].dropna():
                for target, value in changes.get(str(cid), {}).items():
                    if i and applied.get(target) != value:
                        out.setdefault(str(target), []).append((str(eid), t))
                    applied[target] = value
    return out


def experiment_starts(problem) -> dict[str, tuple[float, dict[str, Any]]]:
    """Per experiment id the measurements simulate (``""`` for none), the time its first simulated
    period starts and the condition targets in effect then: the pre-equilibration period's and the
    first period's, the latter winning. A later period's changes are not in it."""
    edf, cdf = problem.experiment_df, problem.condition_df
    changes = {}
    if cdf is not None and len(cdf):
        changes = {
            str(cid): dict(zip(sub[TARGET_ID], sub[TARGET_VALUE]))
            for cid, sub in cdf.groupby(CONDITION_ID, sort=False)
        }
    mdf = problem.measurement_df
    out: dict[str, tuple[float, dict[str, Any]]] = {}
    for eid in sorted(set(mdf[EXPERIMENT_ID])) if mdf is not None and len(mdf) else [""]:
        periods = (
            edf[edf[EXPERIMENT_ID] == eid]
            if edf is not None and eid
            else pd.DataFrame(columns=[TIME, CONDITION_ID])
        )
        times = sorted({float(t) for t in periods[TIME]})
        start = min((t for t in times if t != TIME_PREEQUILIBRATION), default=0.0)
        applied: dict[str, Any] = {}
        for t in (t for t in times if t <= start):
            for cid in periods.loc[periods[TIME] == t, CONDITION_ID].dropna():
                applied.update(changes.get(str(cid), {}))
        out[eid] = (start, applied)
    return out


def placeholder_ids(observable_df) -> set[str]:
    """Every placeholder any observable declares — names the measurement table fills, never
    entities of the model."""
    if observable_df is None:
        return set()
    return {
        p
        for oid in observable_df.index
        for kind in ("observable", "noise")
        for p in placeholders(observable_df, oid, kind)
    }
