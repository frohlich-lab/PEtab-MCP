"""Per-fit settings a caller may set on one ``make_changes`` fit: the AMICI solver's tolerances, the
per-start time limit, the optimizer's iteration limit, and the share of the multistart seeded from
the previous fit.

The server's own defaults stay where they were (the ``PETAB_MCP_FIT_*`` environment variables in
:mod:`fitting`, :data:`fitting.WARM_START_FRACTION`, the session's ``fit_per_start_timeout``); a
:class:`FitSettings` overrides them for ONE fit and is recorded on the version it made. Nothing is
sticky: the next fit runs at the server's defaults again unless it says otherwise, so a version's
settings are always the ones its own call gave, and its meta says so.

Why a module of its own: the bounds and their validation are one contract with the agent, checked
twice (by the tool before any edit applies, so a typo is a pure no-op, and by the session before the
fit), and :func:`solver_tolerances` is the one place a fit's solver is moved off the server's
tolerances and back.

SCORING. Tolerances change the objective, so a fit at the caller's tolerances is never RANKED on
the value its optimizer reached: :func:`fitting.fit_and_simulate` re-scores its optimum at the
server's tolerances, the ones every other version is scored at, and that is the score the version
records (``neg_log_likelihood``, ``criterion_value``). The optimizer's own value is kept beside it
as ``neg_log_likelihood_at_fit_tolerances``. The other settings change how hard the optimum is
searched for, not the objective, so they need no re-score.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, fields
from typing import Any

from .constants import MAX_PER_START_TIMEOUT_FACTOR
from .errors import ValidationError

#: The solver tolerances a fit may set, each to AMICI's getter/setter stem: ``set_<stem>``.
TOLERANCE_STEMS: dict[str, str] = {
    "rtol": "relative_tolerance",
    "atol": "absolute_tolerance",
    "rtol_steady_state": "relative_tolerance_steady_state",
    "atol_steady_state": "absolute_tolerance_steady_state",
}

#: Inclusive bounds on every tolerance. Below 1e-14 CVODES works at round-off and fails to step;
#: above 1e-3 a trajectory is too coarse for a likelihood to mean anything.
TOLERANCE_MIN = 1e-14
TOLERANCE_MAX = 1e-3

#: The shortest per-start time limit, in seconds: below it Fides rarely finishes one iteration of a
#: model worth fitting.
PER_START_TIMEOUT_MIN_S = 5.0

#: Inclusive bounds on Fides' iteration limit (its own default is 1000). The per-start time limit
#: still bounds a start's wall time, so the upper bound only stops a typo.
MAX_ITERATIONS_MIN = 10
MAX_ITERATIONS_MAX = 100_000


@dataclass(frozen=True)
class FitSettings:
    """One fit's overrides; ``None`` keeps the server's default for that setting."""

    rtol: float | None = None
    atol: float | None = None
    rtol_steady_state: float | None = None
    atol_steady_state: float | None = None
    per_start_timeout: float | None = None
    max_iterations: int | None = None
    warm_start_fraction: float | None = None

    @property
    def tolerances(self) -> dict[str, float]:
        """The tolerances this fit sets, by field name."""
        return {k: getattr(self, k) for k in TOLERANCE_STEMS if getattr(self, k) is not None}

    def record(self) -> dict[str, Any]:
        """What this fit set, for the version's meta and its result: the non-default fields only,
        ``{}`` for none. The key the de-dup compares (:mod:`dedup`)."""
        return {
            f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None
        }

    def timeout(self, default: float) -> float:
        return float(self.per_start_timeout) if self.per_start_timeout is not None else default


#: The settings of a fit that sets none.
DEFAULT = FitSettings()


def _number(name: str, value: Any, low: float, high: float) -> float:
    if isinstance(value, bool):
        raise ValidationError(f"fit_settings.{name} must be a number, got {value!r}.")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValidationError(f"fit_settings.{name} must be a number, got {value!r}.") from None
    if not math.isfinite(out) or not low <= out <= high:
        raise ValidationError(
            f"fit_settings.{name} must be from {low:g} to {high:g}, got {value!r}."
        )
    return out


def parse(raw: Any, default_timeout: float) -> FitSettings:
    """``raw`` (a mapping, a :class:`FitSettings` or ``None``) as validated :class:`FitSettings`, or
    a :class:`ValidationError` naming the field and its bounds. ``default_timeout`` is the session's
    per-start time limit, which bounds the one a fit may set
    (:data:`~petab_mcp.constants.MAX_PER_START_TIMEOUT_FACTOR` times it)."""
    if raw is None:
        return DEFAULT
    if isinstance(raw, FitSettings):
        raw = raw.record()
    if hasattr(raw, "model_dump"):
        raw = raw.model_dump(exclude_none=True)
    if not isinstance(raw, dict):
        raise ValidationError(
            "fit_settings is an object of the settings to change, e.g. {rtol: 1e-6, "
            f"warm_start_fraction: 0}}, got {raw!r}."
        )
    known = {f.name for f in fields(FitSettings)}
    if unknown := sorted(set(raw) - known):
        raise ValidationError(
            f"fit_settings has no {', '.join(repr(u) for u in unknown)}; its settings are "
            f"{', '.join(sorted(known))}."
        )
    out: dict[str, Any] = {}
    for name in TOLERANCE_STEMS:
        if raw.get(name) is not None:
            out[name] = _number(name, raw[name], TOLERANCE_MIN, TOLERANCE_MAX)
    if raw.get("per_start_timeout") is not None:
        cap = MAX_PER_START_TIMEOUT_FACTOR * float(default_timeout)
        out["per_start_timeout"] = _number(
            "per_start_timeout", raw["per_start_timeout"], PER_START_TIMEOUT_MIN_S, cap
        )
    if (n := raw.get("max_iterations")) is not None:
        if isinstance(n, bool) or not isinstance(n, (int, float)) or int(n) != n:
            raise ValidationError(f"fit_settings.max_iterations must be an integer, got {n!r}.")
        out["max_iterations"] = int(
            _number("max_iterations", n, MAX_ITERATIONS_MIN, MAX_ITERATIONS_MAX)
        )
    if raw.get("warm_start_fraction") is not None:
        out["warm_start_fraction"] = _number(
            "warm_start_fraction", raw["warm_start_fraction"], 0.0, 1.0
        )
    return FitSettings(**out)


def solver(problem) -> Any:
    """``problem``'s AMICI solver, or ``None`` for an objective that has none."""
    return getattr(getattr(problem, "objective", None), "amici_solver", None)


def current_tolerances(problem) -> dict[str, float]:
    """The tolerances ``problem``'s solver holds now, by field name; ``{}`` without a solver."""
    s = solver(problem)
    if s is None:
        return {}
    out = {}
    for name, stem in TOLERANCE_STEMS.items():
        getter = getattr(s, f"get_{stem}", None)
        if getter is not None:
            out[name] = float(getter())
    return out


@contextlib.contextmanager
def solver_tolerances(problem, settings: FitSettings):
    """``problem``'s AMICI solver at ``settings``' tolerances, the others as they are, restored on
    exit. A no-op for settings that set none.

    Entered around a fit's multistart, before its starts are pickled: AMICI pickles a solver with
    its settings, so a dask or SLURM worker integrates at these tolerances without being told. The
    exit puts the server's tolerances back before the optimum is re-scored."""
    wanted = settings.tolerances
    s = solver(problem)
    if not wanted or s is None:
        yield
        return
    held = {name: getattr(s, f"get_{TOLERANCE_STEMS[name]}")() for name in wanted}
    try:
        for name, value in wanted.items():
            getattr(s, f"set_{TOLERANCE_STEMS[name]}")(value)
        yield
    finally:
        for name, value in held.items():
            getattr(s, f"set_{TOLERANCE_STEMS[name]}")(value)
