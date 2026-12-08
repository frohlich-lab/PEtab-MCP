"""The objective and its gradient at a chosen point of the last fit's estimation problem
(``get_gradient``): where a fit failed, why it stopped, and whether AMICI's sensitivities can be
trusted there.

A fit's starts stop on their first gradient when it is not a number, and a fit converges to the
wrong place when the sensitivities are wrong; neither shows in the fit's tables, and only the
server holds the objective that would show it. Every multistart that runs leaves a
:class:`GradientProbe` on ``session.gradient_probe``: the built pyPESTO problem it minimised, where
each start began and ended, the table's point it started from, and the settings it ran at. A fit
whose every start failed is reverted with its edit, so the probe is the one handle left on that
objective, and it is kept for exactly that.

Read-only by construction, as a diagnosis is (see :class:`fitting.FitRecord`): the probe holds the
BUILT problem, so evaluating it compiles nothing and names no build target, and nothing here writes
to the session or its tables. The probe lives in memory only: a resumed server has none until it
fits.

A separate tool rather than a ``query_data`` table (docs/DESIGN.md: "Fit inspection is SQL"),
because a gradient at a point the caller picks is a computation on the objective, not a view of
what a fit stored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .errors import ValidationError
from .fit_settings import DEFAULT, FitSettings, current_tolerances, solver_tolerances
from .formatting import finite_float as _flt
from .problem import LIN, scale, unscale

#: The points ``get_gradient`` evaluates at.
POINTS = ("optimum", "nominal", "start_end", "start_begin", "values")

#: The most parameters a finite-difference check differentiates: two simulations each. Past it,
#: the ones with the largest gradient (not a number first) are checked, and the result says so.
FD_MAX_PARAMETERS = 40

#: The central-difference step on the estimation scale, relative to ``max(1, |x|)``.
FD_STEP = 1e-4

#: A sensitivity and its central difference DISAGREE when they differ by more than this fraction
#: of the larger, plus the difference's own noise floor (:func:`_fd_floor`).
FD_RTOL = 0.05

#: A coordinate counts as at a bound within this fraction of its range.
AT_BOUND_RTOL = 1e-6

#: The most components ``get_gradient`` lists by default (largest |gradient| first).
DEFAULT_TOP_N = 10


@dataclass
class GradientProbe:
    """One multistart's estimation problem and where its starts went (see the module docstring).

    Coordinates are pyPESTO's FULL vectors on the estimation scale (fixed parameters included);
    ``free`` picks the estimated ones. ``starts`` are in the order of ``optimization_starts``
    (``start`` 0 the best), each ``(x0, x, fval, exitflag)`` with ``x`` ``None`` where the start
    ended without one. ``version`` is the version the fit committed, set by the session after its
    snapshot; ``None`` for a fit that produced none."""

    problem: Any
    x_names: tuple[str, ...]
    free: tuple[int, ...]
    scales: tuple[str, ...]
    lb: tuple[float, ...]
    ub: tuple[float, ...]
    x_nominal: tuple[float, ...] | None
    starts: tuple[tuple[Any, Any, float | None, str | None], ...]
    settings: FitSettings
    inner: tuple[str, ...]
    structure_hash: str
    version: int | None = None

    @classmethod
    def from_result(
        cls,
        problem,
        result,
        *,
        x_nominal,
        settings: FitSettings | None,
        inner: list[str],
        structure_hash: str,
    ) -> GradientProbe:
        import numpy as np

        names = tuple(str(n) for n in problem.x_names)
        free_idx = getattr(problem, "x_free_indices", None)
        free = tuple(range(len(names))) if free_idx is None else tuple(int(i) for i in free_idx)
        dim_full = len(names)

        def full(x):
            if x is None:
                return None
            x = np.asarray(x, dtype=float).ravel()
            if len(x) == dim_full:
                return tuple(float(v) for v in x)
            if len(x) == len(free):
                out = np.full(dim_full, np.nan)
                out[list(free)] = x
                return tuple(float(v) for v in out)
            return None

        starts = []
        for start in result.optimize_result.list:
            flag = start.get("exitflag")
            starts.append(
                (
                    full(start.get("x0")),
                    full(start.get("x")),
                    _flt(start.get("fval")),
                    None if flag is None else str(flag).removeprefix("ExitFlag."),
                )
            )
        nominal = None
        if x_nominal is not None:
            xn = np.asarray(x_nominal, dtype=float).ravel()
            if len(xn) == len(free):
                nominal = tuple(float(v) for v in xn)
        return cls(
            problem=problem,
            x_names=names,
            free=free,
            scales=tuple(str(s) for s in problem.x_scales),
            lb=tuple(float(v) for v in np.asarray(problem.lb, dtype=float).ravel()),
            ub=tuple(float(v) for v in np.asarray(problem.ub, dtype=float).ravel()),
            x_nominal=nominal,
            starts=tuple(starts),
            settings=settings or DEFAULT,
            inner=tuple(inner),
            structure_hash=structure_hash,
        )

    @property
    def free_names(self) -> list[str]:
        return [self.x_names[i] for i in self.free]

    @property
    def optimum(self) -> tuple[float, ...] | None:
        """The best start's end point, FREE coordinates; ``None`` when no start ended on one."""
        if not self.starts or self.starts[0][1] is None:
            return None
        return tuple(self.starts[0][1][i] for i in self.free)


def _point(probe: GradientProbe, at: str, start: int | None, values: dict[str, Any] | None):
    """The FREE coordinates ``at`` names, and a label saying which point they are."""
    if at not in POINTS:
        raise ValidationError(f"`at` must be one of {', '.join(POINTS)}, got {at!r}.")
    if at in ("start_end", "start_begin"):
        if start is None:
            raise ValidationError(f"`at='{at}'` needs `start`, a row of `optimization_starts`.")
        if not isinstance(start, int) or not 0 <= start < len(probe.starts):
            raise ValidationError(
                f"`start` must be from 0 to {len(probe.starts) - 1} (`optimization_starts.start`, "
                f"0 the best), got {start!r}."
            )
        x0, x, fval, flag = probe.starts[start]
        point = x if at == "start_end" else x0
        label = f"start {start} ({flag or 'no exit flag'}), where it " + (
            "ended" if at == "start_end" else "began"
        )
        if point is None and at == "start_end":
            raise ValidationError(
                f"start {start} ended without a point ({flag}); ask for `at='start_begin'`, "
                "where it began."
            )
        if point is None:
            raise ValidationError(f"start {start} has no recorded start point.")
        return [point[i] for i in probe.free], label
    if at == "nominal":
        if probe.x_nominal is None:
            raise ValidationError(
                "this fit's starting table has no usable value for every parameter."
            )
        return list(probe.x_nominal), "the parameter table as the fit started from it"
    base = probe.optimum
    label = "the fit's optimum"
    if base is None:
        if at == "optimum":
            raise ValidationError(
                "this fit reached no optimum: every start failed. Ask for `at='nominal'` (where "
                "the warm starts began) or a start's point (`at='start_begin'`, `start=N`)."
            )
        base, label = probe.x_nominal, "the fit's starting table"
    if base is None:
        raise ValidationError("this fit has no point to set `values` on.")
    if at == "optimum":
        if values:
            raise ValidationError("`values` go with `at='values'`.")
        return list(base), label
    # at == "values": linear values for named parameters, on top of the optimum (or the start).
    if not values:
        raise ValidationError("`at='values'` needs `values`: {parameter id: linear value}.")
    names = probe.free_names
    unknown = sorted(set(values) - set(names))
    if unknown:
        inner = sorted(set(unknown) & set(probe.inner))
        raise ValidationError(
            f"`values` names {', '.join(map(repr, unknown))}, not an outer estimated parameter of "
            f"this fit ({', '.join(names)})"
            + (f"; {', '.join(inner)} are solved at every evaluation" if inner else "")
            + "."
        )
    x = list(base)
    for pid, v in values.items():
        j = names.index(pid)
        sc = probe.scales[probe.free[j]]
        val = _flt(v)
        if val is None or (sc != LIN and val <= 0):
            raise ValidationError(
                f"`values[{pid!r}]` must be a finite number{'' if sc == LIN else ' > 0'} (linear, "
                f"its scale is {sc}), got {v!r}."
            )
        x[j] = float(scale(val, sc))
    return x, f"{label}, with {', '.join(sorted(values))} set"


def _evaluate(problem, x, sensi_orders):
    """``(fval, grad, rdatas, error)`` of ``problem``'s objective at ``x``."""
    import numpy as np
    from pypesto.C import FVAL, GRAD, RDATAS

    try:
        ret = problem.objective(
            np.asarray(x, dtype=float), sensi_orders=sensi_orders, return_dict=True
        )
    except Exception as exc:  # noqa: BLE001 - a raise IS the finding
        return None, None, [], f"{type(exc).__name__}: {str(exc)[:200]}"
    grad = ret.get(GRAD)
    grad = None if grad is None else np.ravel(np.asarray(grad, dtype=float))
    return _flt(ret.get(FVAL)), grad, ret.get(RDATAS) or [], None


def _fd_floor(fval: float | None, rtol: float, h: float) -> float:
    """The noise a central difference of step ``h`` carries from an objective integrated at
    relative tolerance ``rtol``: about ``rtol * |f| / h``, times ten for margin."""
    return 10.0 * rtol * max(1.0, abs(fval or 0.0)) / h


def _finite_differences(probe, x, grad, fval, rtol):
    """Central differences of the objective against ``grad``, the sensitivities, per parameter."""
    names = probe.free_names
    order = sorted(
        range(len(names)),
        key=lambda j: (math.isfinite(grad[j]), -abs(grad[j]) if math.isfinite(grad[j]) else 0.0),
    )
    checked = order[:FD_MAX_PARAMETERS]
    rows, agree, unavailable = [], 0, []
    for j in checked:
        h = FD_STEP * max(1.0, abs(x[j]))
        up, down = list(x), list(x)
        up[j] += h
        down[j] -= h
        f_up, _, _, _ = _evaluate(probe.problem, up, (0,))
        f_down, _, _, _ = _evaluate(probe.problem, down, (0,))
        if f_up is None or f_down is None:
            unavailable.append(names[j])
            continue
        fd = (f_up - f_down) / (2 * h)
        g = float(grad[j])
        tol = FD_RTOL * max(abs(g) if math.isfinite(g) else 0.0, abs(fd)) + _fd_floor(fval, rtol, h)
        if math.isfinite(g) and abs(g - fd) <= tol:
            agree += 1
            continue
        rows.append(
            {
                "parameter": names[j],
                "sensitivity": g if math.isfinite(g) else str(g),
                "finite_difference": fd,
                "tolerance": tol,
            }
        )
    out: dict[str, Any] = {
        "n_checked": len(checked),
        "n_agree": agree,
        "disagree": rows,
        "step": f"{FD_STEP:g} x max(1, |x|) on the estimation scale, central",
    }
    if unavailable:
        out["no_value_within_step"] = unavailable
    if len(checked) < len(names):
        out["note"] = (
            f"checked the {len(checked)} of {len(names)} parameters with the largest gradient "
            "(not a number first)"
        )
    return out


def evaluate(
    probe: GradientProbe,
    *,
    at: str = "optimum",
    start: int | None = None,
    values: dict[str, Any] | None = None,
    finite_differences: bool = False,
    top_n: int = DEFAULT_TOP_N,
) -> dict[str, Any]:
    """``get_gradient``'s answer: the objective and its gradient at the point ``at`` names, at the
    tolerances the fit ran at, with the components that are not a number, the gradient's norm and
    its norm projected onto the bounds, the experiments AMICI failed in, and optionally a
    finite-difference check."""
    import numpy as np

    from .fitting import amici_failures

    if not isinstance(top_n, int) or top_n < 0:
        raise ValidationError(f"top_n must be an integer >= 0, got {top_n!r}.")
    x, label = _point(probe, at, start, values)
    problem = probe.problem
    with solver_tolerances(problem, probe.settings):
        tolerances = current_tolerances(problem)
        fval, grad, rdatas, error = _evaluate(problem, x, (0, 1))
        names = probe.free_names
        if grad is None or len(grad) != len(names):
            grad = None
        failures = []
        if error:
            failures.append(f"the objective raised {error}")
        try:
            failures += amici_failures(rdatas)
        except Exception:  # noqa: BLE001 - a status this AMICI cannot name is still a failure
            failures += [
                f"`{getattr(rd, 'id', '?')}` failed" for rd in rdatas if getattr(rd, "status", 0)
            ]
        fd = None
        if finite_differences and grad is not None:
            fd = _finite_differences(probe, x, grad, fval, tolerances.get("rtol", 1e-8))
    out: dict[str, Any] = {
        "fit": {
            "version": probe.version,
            "committed": probe.version is not None,
            **({"fit_settings": probe.settings.record()} if probe.settings.record() else {}),
        },
        "point": label,
        "neg_log_likelihood": fval,
        "tolerances": tolerances,
        "gradient_scale": "each parameter's estimation scale (d nll / d log10(p) for a log10 one)",
    }
    if probe.inner:
        out["inner_parameters"] = list(probe.inner)
    if failures:
        out["simulation_failures"] = failures
    if grad is None:
        out["gradient"] = None
        if not failures:
            out["simulation_failures"] = ["the objective returned no gradient"]
        return out
    finite = np.isfinite(grad)
    free = probe.free
    lb, ub = np.asarray(probe.lb, dtype=float), np.asarray(probe.ub, dtype=float)
    span = np.where(np.isfinite(ub - lb), ub - lb, 1.0)
    xa = np.asarray(x, dtype=float)
    at_lb = xa <= lb + AT_BOUND_RTOL * span
    at_ub = xa >= ub - AT_BOUND_RTOL * span
    # A descent step (-g) that would leave the box is not one the optimizer can take there.
    projected = np.where((at_lb & (grad > 0)) | (at_ub & (grad < 0)), 0.0, grad)
    out["n_parameters"] = len(names)
    out["non_finite"] = [n for n, ok in zip(names, finite) if not ok]
    out["gradient_norm"] = float(np.linalg.norm(grad[finite])) if finite.any() else None
    out["projected_gradient_norm"] = (
        float(np.linalg.norm(projected[finite])) if finite.any() else None
    )
    order = sorted((j for j in range(len(names)) if finite[j]), key=lambda j: -abs(float(grad[j])))
    out["largest"] = [
        {
            "parameter": names[j],
            "gradient": float(grad[j]),
            "value": float(unscale(xa[j], probe.scales[free[j]])),
            "scale": probe.scales[free[j]],
            **({"at_bound": "lower" if at_lb[j] else "upper"} if at_lb[j] or at_ub[j] else {}),
        }
        for j in order[:top_n]
    ]
    if fd is not None:
        out["finite_differences"] = fd
    return out
