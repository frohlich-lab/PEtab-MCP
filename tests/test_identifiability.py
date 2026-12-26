"""Unit tests for the identifiability statistics core (:func:`identifiability._identifiability_stats`).

These exercise the pure math — FIM -> SE / marginal & partial correlations / flat eigen-directions
/ candidates, plus the multistart-spread signal — with hand-built matrices, so no AMICI/pyPESTO
fit is needed. The pyPESTO glue (`_compute_fim`, `identifiability`) is covered by the tests that
run a real fit, not here.
"""

from __future__ import annotations

import numpy as np
import pytest

from petab_mcp.identifiability import (
    _identifiability_stats,
    _multistart_spread,
    identifiability,
    merge_candidates,
    pin_image,
)


def _meta(*ids, scale="log10", est_scaled=1.0, at_bound=False):
    return [
        {
            "id": i,
            "scale": scale,
            "estimate": 10.0,
            "estimate_scaled": est_scaled,
            "at_bound": at_bound,
        }
        for i in ids
    ]


class _StubObjective:
    """What ``_compute_fim`` FALLS BACK to when an objective has no residual mode (this one takes
    no ``mode``, so the row-built FIM is unreachable through it): a Hessian, or an sres to square,
    at a point. Substituted so the ASSEMBLY around the FIM — the record, the coordinate order, the
    staleness label — is testable without an AMICI build."""

    def __init__(self, hess=None, sres=None):
        self.hess, self.sres = hess, sres
        self.calls: list[tuple] = []

    def __call__(self, x, sensi_orders=(0,), return_dict=False):
        self.calls.append((tuple(np.asarray(x, float)), sensi_orders))
        if sensi_orders == (0, 1, 2):
            if self.hess is None:
                raise RuntimeError("order-2 sensitivities unsupported for this objective")
            return {"fval": 1.0, "hess": self.hess}
        return {"fval": 1.0, "sres": self.sres}


class _StubProblem:
    def __init__(self, objective, x_names):
        self.objective = objective
        self.x_names = list(x_names)


def _record(
    session,
    *,
    names=("k1", "k2"),
    x=(0.0, -1.0),
    hess=None,
    sres=None,
    scales=("log10", "log10"),
    lb=(-4.0, -4.0),
    ub=(2.0, 2.0),
    objective=None,
    inner=None,
    optimization=None,
    structure_hash=None,
    problem_hash=None,
):
    """A :class:`fitting.FitRecord` over the toy problem, with the FIM source stubbed."""
    from petab_mcp.fitting import FitRecord
    from petab_mcp.parameters import structure_fingerprint

    return FitRecord(
        pypesto_problem=_StubProblem(objective or _StubObjective(hess=hess, sres=sres), names),
        problem=session.problem,
        structure_hash=structure_hash
        or structure_fingerprint(session.problem.model.sbml_model, session.problem.parameter_df),
        problem_hash=problem_hash or session.problem_hash(),
        x_names=tuple(names),
        x_free=tuple(x),
        scales=tuple(scales),
        lb=tuple(lb),
        ub=tuple(ub),
        optimization=optimization,
        inner=inner or {},
    )


def test_collinear_pair_flagged_via_singular_fim():
    # a,b perfectly collinear (rank-1 block); c well determined.
    fim = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 4.0]])
    out = _identifiability_stats(_meta("a", "b", "c"), fim, {}, corr_threshold=0.9)

    assert out["available"] and out["method"] == "fim"
    assert out["n_estimated"] == 3
    assert out["fim"]["rank"] == 2 and out["fim"]["rank_deficient"] is True

    # the data fix a+b, so what one gains the other loses: marginal correlation a-b ~ -1
    ab = [c for c in out["correlations"] if {c["a"], c["b"]} == {"a", "b"}]
    assert ab and ab[0]["r"] == pytest.approx(-1.0, abs=1e-6)
    # partial correlation a-b ~ -1 (from the precision/FIM directly)
    pab = [p for p in out["partial_correlations"] if {p["a"], p["b"]} == {"a", "b"}]
    assert pab and pab[0]["pr"] == pytest.approx(-1.0, abs=1e-6)

    # the a-b difference is a flat direction
    assert out["flat_directions"]
    flat_members = {p["id"] for d in out["flat_directions"] for p in d["participants"]}
    assert {"a", "b"} <= flat_members

    # a and b are simplification candidates; c is not
    cand = {c["id"] for c in out["candidates"]}
    assert {"a", "b"} <= cand and "c" not in cand
    # collinearity reason names the partner
    reasons_a = next(c["reasons"] for c in out["candidates"] if c["id"] == "a")
    assert any("collinear_with:b" in r for r in reasons_a)


@pytest.mark.parametrize("noise", [0.0, 1e-7])
def test_a_parameter_the_data_cannot_determine_has_no_small_standard_error(noise):
    """REGRESSION: a pseudo-inverse gives a flat direction variance 0, so with only k1*kx
    identifiable each was reported known to 1.6%, correlated +1, and a relative noise of 1e-7 in
    the sensitivities flipped that to undetermined and -1."""
    rows = np.array([[3.0, 3.0, 2.0], [5.0, 5.0 * (1 + noise), -4.0], [7.0, 7.0, 2.0]])
    out = _identifiability_stats(_meta("k1", "kx", "k2"), rows.T @ rows, {})
    p = {x["id"]: x for x in out["parameters"]}
    assert min(p["k1"]["se_scaled"], p["kx"]["se_scaled"]) > 1e3
    assert p["k1"]["fold_uncertainty"] is None
    assert 0.2 < p["k2"]["se_scaled"] < 0.3  # 24**-0.5, and what the noise adds
    assert out["correlations"] == [{"a": "k1", "b": "kx", "r": -1.0}]


@pytest.mark.parametrize("noise", [0.0, 1e-7])
@pytest.mark.parametrize("stiff", [1.0, 1e4, 1e7])
def test_the_rank_and_the_standard_errors_agree_on_what_the_data_determine(noise, stiff):
    """REGRESSION: with a and b entering only as a*b, a relative noise of 1e-7 in the sensitivities
    made the rank 4 beside a standard error of 7000 decades, and where the pair was stiff the noise
    read as curvature, so that a and b had a standard error of 0.03 decades."""
    rng = np.random.default_rng(0)
    r = rng.normal(size=(12, 3)) * [10.0 * stiff, 10.0, 10.0]
    rows = np.column_stack([r[:, 0], r[:, 0], r[:, 1], r[:, 2]])
    rows *= 1 + noise * rng.normal(size=rows.shape)
    out = _identifiability_stats(_meta(*"abcd"), rows.T @ rows, {})
    assert out["fim"]["rank"] == 3 and out["fim"]["rank_deficient"] is True
    se = [p["se_scaled"] for p in out["parameters"]]
    assert min(se[:2]) > 5e3
    assert se[2:] == pytest.approx(np.sqrt(np.diag(np.linalg.inv(r.T @ r))[1:]), rel=0.1)


def test_a_stiff_parameter_leaves_the_others_in_the_rank():
    """REGRESSION: one parameter with sensitivities of 1e9 set the numerical floor of the other two,
    so a FIM that determines all three had rank 1."""
    rows = np.random.default_rng(0).normal(size=(12, 3)) * [1e9, 1.0, 1.0]
    out = _identifiability_stats(_meta(*"abc"), rows.T @ rows, {})
    assert out["fim"]["rank"] == 3 and out["fim"]["rank_deficient"] is False


@pytest.mark.parametrize("inert", [1e-5, 1e-8])
def test_an_inert_parameter_leaves_a_correlated_pair_determined(inert):
    """Under one threshold on the unit-diagonal FIM's eigenvectors, the inert `z` mixed into the
    direction a - b, whose standard error is 3 decades, and it read as undetermined too."""
    r = np.random.default_rng(1).normal(size=(12, 4)) * [10.0, 0.1, 10.0, inert]
    rows = np.column_stack([r[:, 0], r[:, 0] + r[:, 1], r[:, 2], r[:, 3]])
    H = rows.T @ rows
    out = _identifiability_stats(_meta(*"abcz"), H, {})
    assert out["fim"]["rank"] == 3
    se = [p["se_scaled"] for p in out["parameters"]]
    assert se[:3] == pytest.approx(np.sqrt(np.diag(np.linalg.inv(H[:3, :3]))), rel=1e-2)
    assert se[3] is None


def _fit(session, names, nll, hess, *, x=0.0, scale="log10", lb=-4.0, ub=4.0):
    """A fit of the objective ``nll``, with the Hessian ``hess`` at its optimum ``x``."""

    def objective(point, sensi_orders=(0,), return_dict=False):
        fval = float(nll(np.asarray(point)))
        return {"fval": fval, "hess": hess} if return_dict else fval

    n = len(names)
    at = {"x": (x,) * n, "scales": (scale,) * n, "lb": (lb,) * n, "ub": (ub,) * n}
    session.fit_record = _record(session, names=names, objective=objective, **at)


def _fit_quadratic(session, names, rows):
    """``|rows @ x|² / 2``, which simulates within 30 decades of the optimum."""
    rows = np.asarray(rows, float)

    def nll(x):
        assert np.abs(x).max() < 30, "not simulable"
        return ((rows @ x) ** 2).sum() / 2

    _fit(session, names, nll, rows.T @ rows)


def test_a_pin_moves_only_the_members_of_its_own_symmetry(session):
    """REGRESSION: with a*b and c*d fixed and both in every readout, the two flat eigenvectors are
    an arbitrary basis of the plane they span, and pinning `a` along one of them moved c and d.
    The 1e-8 is a real fit's: the sensitivities of a and b agree only that far."""
    rows = np.array([[20.0, 20.0, 10.0, 10.0], [10.0, 10.0, 30.0, 30.0], [5.0, 5.0, 0.0, 0.0]])
    rows[0, 0] *= 1 + 1e-8
    _fit_quadratic(session, ("a", "b", "c", "d"), rows)
    assert pin_image(session, "a", 10.0) == {"b": pytest.approx(0.1, rel=1e-5)}
    assert pin_image(session, "c", 10.0) == {"d": pytest.approx(0.1, rel=1e-5)}


def test_a_pin_follows_a_symmetry_many_parameters_share(session):
    """REGRESSION: a unit eigenvector shared by 60 parameters has components of 0.13, below the
    weight that made a member, so none of them could be pinned."""
    names = tuple(f"p{i}" for i in range(60))
    _fit_quadratic(session, names, 10 * (np.eye(60) - np.ones((60, 60)) / 60))
    assert pin_image(session, "p0", 10.0) == {n: pytest.approx(10.0) for n in names[1:]}


def test_a_parameter_the_data_set_is_not_pinned(session):
    """One flat relative to the FIM's largest eigenvalue is still set where a decade costs nll."""
    _fit_quadratic(session, ("a", "b"), np.diag([1000.0, 1.0]))
    assert "no flat direction" in pin_image(session, "b", 1.0)


@pytest.mark.parametrize("rows", [[[0.5, 1e6]], [[1e7, 1e7]], [[1e9, 1e9]]])
def test_a_pin_applies_the_values_it_verified(session, rows):
    """REGRESSION: a move of 5e-7 decades was left out after the fit was verified with it, though
    `b` is so sensitive that leaving it out cost 0.125 nll; and an exact symmetry was refused at
    the numerical floor of its own FIM, read as curvature."""
    _fit_quadratic(session, ("a", "b"), rows)
    image = pin_image(session, "a", 10.0)
    objective = session.fit_record.pypesto_problem.objective
    assert objective([1.0, np.log10(image["b"])]) < 1e-3


@pytest.mark.parametrize("quartic, pinned", [(1.0, False), (0.0, True)])
def test_a_pin_at_a_linear_0_is_tried_away_from_the_optimum(session, quartic, pinned):
    """REGRESSION: the point beyond the pin was ten times its value, which at 0 is the optimum
    again, so a parameter whose unit step costs 0.5 nll was pinned."""

    def nll(x):
        return (quartic * x[0] ** 4 + 1e-4 * x[0] ** 2) / 2

    _fit(session, ("a",), nll, np.array([[1e-4]]), scale="lin")
    image = pin_image(session, "a", 0.0)
    assert image == {} if pinned else "no flat direction" in image


def test_a_stiff_parameter_leaves_the_others_their_own_uncertainty():
    """REGRESSION: one numerical floor for the whole FIM, set by its most sensitive parameter, was
    read as curvature: the undetermined a and b had an SE of 0.02, and c a quarter of its own."""
    rows = np.array([[1e9, 1e9, 0.0, 0.0], [0.0, 0.0, 10.0, -10.0], [0.0, 0.0, 10.0, 10.0]])
    out = _identifiability_stats(_meta("a", "b", "c", "d"), rows.T @ rows, {})
    se = {p["id"]: p["se_scaled"] for p in out["parameters"]}
    assert min(se["a"], se["b"]) > 5
    assert se["c"] == se["d"] == pytest.approx(0.0707, abs=1e-4)
    ties = merge_candidates(rows.T @ rows, list("abcd"), [1.0, 0.0, 1.0, 0.0])["ties"]
    price = {tuple(t["parameters"]): t["dnll"] for t in ties}
    assert price["a", "b"] < 0.01 and price["c", "d"] == pytest.approx(50.0)


def test_a_nearly_inert_parameter_changes_nothing_for_the_others():
    """REGRESSION: sensitivities of 1e-9, all solver noise, were scaled up to count as data. They
    absorbed the fit, so that the others' standard errors were too wide and their merges too
    cheap."""
    rows = np.random.default_rng(3).normal(size=(4, 4)) * [10.0, 10.0, 10.0, 1e-9]
    H = rows.T @ rows

    def read(n):
        out = _identifiability_stats(_meta(*"abcz"[:n]), H[:n, :n], {})
        ties = merge_candidates(H[:n, :n], "abcz"[:n], [1.0, 0.0, 2.0, 0.0][:n], top_n=9)["ties"]
        price = {tuple(t["parameters"]): t["dnll"] for t in ties}
        se = [p["se_scaled"] for p in out["parameters"][:3]]
        return [*se, price["a", "b"], price["a", "c"], price["b", "c"]]

    assert read(4) == pytest.approx(read(3), rel=1e-3)


def test_a_pin_leaves_a_nearly_inert_parameter_near_its_estimate(session):
    """REGRESSION: a parameter whose sensitivities are solver noise went along with the pin by up to
    thousands of decades, where nothing simulates, and the pin was refused."""
    rows = np.random.default_rng(3).normal(size=(4, 4)) * [10.0, 10.0, 10.0, 1e-9]
    rows[:, 1] = rows[:, 0] * (1 + 1e-9 * rows[:, 2])
    _fit_quadratic(session, tuple("abcz"), rows)
    assert pin_image(session, "a", 10.0) == {"b": pytest.approx(0.1, rel=1e-5)}


def test_a_bound_holds_its_parameter_for_the_uncertainty_of_the_others():
    """REGRESSION: with only k1*kx identifiable and k1 at its bound, the data determine kx; it was
    reported undetermined, and its merges free, beside a rank that left k1 out."""
    rows = np.array([[90.0, 90.0, 1.0], [10.0, 10.0, 50.0]])
    H, names, theta = rows.T @ rows, ["k1", "kx", "k2"], [1.0, 0.5, 0.0]
    out = _identifiability_stats(_meta("k1", at_bound=True) + _meta("kx", "k2"), H, {})
    k1, kx, _ = out["parameters"]
    assert k1["se_scaled"] is None and kx["se_scaled"] == pytest.approx(0.011, abs=1e-3)
    assert out["correlations"] == out["partial_correlations"] == []
    assert [c["id"] for c in out["candidates"]] == ["k1"]

    held = merge_candidates(H, names, theta, at_bound=[True, False, False])["ties"]
    assert held == merge_candidates(H[1:, 1:], names[1:], theta[1:])["ties"]


@pytest.mark.parametrize("stiff", [1e7, 1e8])
def test_a_stiff_symmetry_leaves_its_neighbours_their_own_uncertainty(stiff):
    """REGRESSION: a flat direction's variance was set by the stiffest of them all, so noise of
    1e-8 in the sensitivities of an ordinary symmetry reached a parameter the data determine."""
    rng = np.random.default_rng(1)
    r = rng.normal(size=(8, 3)) * [stiff, 10.0, 10.0]
    rows = np.column_stack([r[:, 0], r[:, 0], r[:, 1], r[:, 1], r[:, 2]])
    rows *= 1 + 1e-8 * rng.normal(size=rows.shape)
    out = _identifiability_stats(_meta(*"abcde"), rows.T @ rows, {})
    se = {p["id"]: p["se_scaled"] for p in out["parameters"]}
    assert se["e"] == pytest.approx(np.linalg.inv(r.T @ r)[2, 2] ** 0.5, rel=0.05)
    assert min(se[i] for i in "abcd") > 5


def test_a_vanishing_sensitivity_leaves_no_infinity_in_the_payload():
    """REGRESSION: a sensitivity of 1e-157 put `Infinity` in the payload, which is no JSON."""
    import json

    out = _identifiability_stats(_meta("a", "b"), np.diag([1e-314, 1.0]), {})
    json.dumps(out, allow_nan=False)
    assert [p["se_scaled"] for p in out["parameters"]] == [None, 1.0]


def test_a_pin_makes_the_small_moves_that_add_up(session):
    """REGRESSION: each of 40 compensating moves cost less than the cutoff and was left out, and
    together they cost more than the pin's tolerance."""
    names = tuple(f"p{i}" for i in range(41))
    _fit_quadratic(session, names, [[2.0] + [1.0] * 40])
    assert set(pin_image(session, "p0", 10**0.025)) == set(names[1:])


def test_a_linear_pin_is_tried_inside_the_box(session):
    """REGRESSION: `at + (ub - at)` can round to just above `ub`, and the check then stepped the
    other way, to -0.606 here."""

    def nll(x):
        return 0.0 if 0.0 <= x[0] <= 1.7 else np.nan

    _fit(session, ("a",), nll, np.zeros((1, 1)), x=0.6, scale="lin", lb=0.0, ub=1.7)
    assert pin_image(session, "a", 0.547) == {}


def test_the_multistart_spread_reads_near_optimal_starts_only():
    """REGRESSION: with fewer than three starts within 1 nll of the best, the best five were read
    instead, however bad, so one good start among failed ones made every parameter unstable."""
    starts = [{"fval": f, "x": [x]} for f, x in ((0.0, 1.0), (50.0, -3.0), (90.0, 2.0))]
    assert _multistart_spread({"x_names": ["a"], "starts": starts}, ["a"]) == {}
    starts.append({"fval": 0.5, "x": [1.2]})
    spread = _multistart_spread({"x_names": ["a"], "starts": starts}, ["a"])
    assert spread["a"]["n"] == 2 and spread["a"]["min"] == 1.0 and spread["a"]["max"] == 1.2


def test_a_flat_direction_names_no_parameter_pinned_at_a_bound():
    """Issue #338: a pinned parameter's zero-curvature axis was named as a flat direction, and
    agents spent 6-11 h remapping it; the rank it dropped refused true models at the finish. Its
    bound holds it, so the rank and the directions are those of the parameters inside their
    bounds; `at_bound` still names it as a candidate."""
    meta = _meta("a", "b", "c")
    meta[0]["at_bound"] = True
    # a pinned with no curvature at all; b and c collinear
    fim = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    out = _identifiability_stats(meta, fim, {})
    assert [{p["id"] for p in d["participants"]} for d in out["flat_directions"]] == [{"b", "c"}]
    assert out["fim"] == {
        "rank": 1,
        "n_estimated": 3,
        "n_at_bound": 1,
        "condition": out["fim"]["condition"],
        "rank_deficient": True,
    }
    assert "at_bound" in next(c["reasons"] for c in out["candidates"] if c["id"] == "a")
    # ...and a pinned parameter alone leaves no direction to name and no rank deficiency
    out = _identifiability_stats(meta, np.diag([0.0, 4.0, 4.0]), {})
    assert out["flat_directions"] == []
    assert out["fim"]["rank"] == 2 and out["fim"]["rank_deficient"] is False


def test_a_parameter_the_data_do_not_see_has_no_error_rather_than_none_at_all():
    """The inversion drops an axis below what it resolves, which read as a standard error of 0,
    and the round-off left in its row correlated it with others. `a` is one a solved scale makes up
    for."""
    fim = np.diag([1e-28, 4.0, 4.0])
    fim[0, 1] = fim[1, 0] = 2e-14
    out = _identifiability_stats(_meta("a", "b", "c"), fim, {})
    per = {p["id"]: p for p in out["parameters"]}
    assert per["a"]["se_scaled"] is None and per["a"]["fold_uncertainty"] is None
    assert per["b"]["se_scaled"] == pytest.approx(0.5)
    assert out["correlations"] == [] and out["partial_correlations"] == []
    assert [[p["id"] for p in d["participants"]] for d in out["flat_directions"]] == [["a"]]


def test_well_identified_has_no_flags():
    fim = np.diag([4.0, 4.0, 4.0])
    out = _identifiability_stats(_meta("a", "b", "c"), fim, {})
    assert out["available"] and out["method"] == "fim"
    assert out["correlations"] == [] and out["partial_correlations"] == []
    assert out["flat_directions"] == []
    assert out["candidates"] == []
    assert out["fim"]["rank"] == 3 and out["fim"]["rank_deficient"] is False
    # SE = sqrt(1/4) = 0.5 on the scaled axis; fold = 10**0.5 for a log10 parameter
    p = {x["id"]: x for x in out["parameters"]}
    assert p["a"]["se_scaled"] == pytest.approx(0.5, abs=1e-6)
    assert p["a"]["fold_uncertainty"] == pytest.approx(10**0.5, rel=1e-3)


def test_multistart_spread_flags_unstable_parameter():
    fim = np.diag([4.0, 4.0])
    spread = {
        "a": {"std": 0.7, "min": -0.5, "max": 1.5, "n": 5},
        "b": {"std": 0.01, "min": 0.99, "max": 1.01, "n": 5},
    }
    out = _identifiability_stats(_meta("a", "b"), fim, spread, spread_unstable=0.5)
    assert out["method"] == "fim+multistart"
    p = {x["id"]: x for x in out["parameters"]}
    assert p["a"]["multistart_std"] == 0.7 and p["a"]["multistart_range"] == pytest.approx(2.0)
    cand = {c["id"] for c in out["candidates"]}
    assert "a" in cand and "b" not in cand
    assert any(
        "multistart_unstable" in r
        for r in next(c["reasons"] for c in out["candidates"] if c["id"] == "a")
    )


def test_spread_only_when_no_fim():
    spread = {"a": {"std": 0.9, "min": 0.0, "max": 2.0, "n": 4}}
    out = _identifiability_stats(_meta("a", "b"), None, spread)
    assert out["method"] == "multistart"
    assert out["fim"] is None
    assert out["correlations"] == [] and out["flat_directions"] == []
    assert {x["id"]: x for x in out["parameters"]}["a"]["se_scaled"] is None
    assert {c["id"] for c in out["candidates"]} == {"a"}


def test_at_bound_is_a_candidate():
    fim = np.diag([4.0, 4.0])
    meta = _meta("a", "b")
    meta[0]["at_bound"] = True
    out = _identifiability_stats(meta, fim, {})
    a = next(c for c in out["candidates"] if c["id"] == "a")
    assert "at_bound" in a["reasons"]
    assert "b" not in {c["id"] for c in out["candidates"]}


def test_a_bound_is_reported_without_a_fim_or_a_spread():
    """REGRESSION: with one start near the best there is no spread, and a fit whose FIM failed then
    had no diagnosis at all, though it knew which parameters sat at a bound."""
    out = _identifiability_stats(_meta("a", at_bound=True) + _meta("b"), None, {})
    assert out["available"] is True and out["method"] == "bounds"
    assert [c["id"] for c in out["candidates"]] == ["a"]


def test_no_signal_reports_unavailable():
    out = _identifiability_stats(_meta("a"), None, {})
    assert out["available"] is False and out["method"] == "none"
    assert out["candidates"] == []


def test_an_unevaluable_objective_degrades_to_the_spread(session):
    """A FIM failure drops the correlation half and keeps the rest — the free parameters are the
    RECORD's either way, so the payload's coordinate list never depends on the FIM succeeding."""
    session.fit_record = _record(session, hess=None, sres=None)  # neither order works

    out = identifiability(session)

    assert out["fim"] is None and out["merge_candidates"] is None
    assert [p["id"] for p in out["parameters"]] == ["k1", "k2"]


# -- which FIM the diagnosis inverts ---------------------------------------
class _SigmaFlag:
    """An AMICI model reduced to the flag :func:`identifiability._fim_from_rows` toggles."""

    def __init__(self):
        self.sigma_residuals = False
        self.flags_seen: list[bool] = []

    def get_add_sigma_residuals(self):
        return self.sigma_residuals

    def set_add_sigma_residuals(self, flag):
        self.sigma_residuals = bool(flag)


class _RowsObjective:
    """A built objective in the shape the row-built FIM is driven through: residual mode with
    AMICI's sigma pseudo-residuals, an AMICI model whose flag it toggles — and a DIFFERENT `hess`,
    so which of the two the diagnosis inverts is observable rather than inferred."""

    def __init__(self, res, sres, blocks, hess):
        self.amici_model = _SigmaFlag()
        self.res, self.sres, self.blocks, self.hess = res, sres, blocks, hess

    def __call__(self, x, sensi_orders=(0,), mode="mode_fun", return_dict=False):
        if mode != "mode_res":
            return {"fval": 1.0, "hess": self.hess}
        self.amici_model.flags_seen.append(self.amici_model.sigma_residuals)
        return {
            "res": self.res,
            "sres": self.sres,
            "rdatas": [{"res": [0.0] * b} for b in self.blocks],
        }


def _sigma_objective():
    """One estimated parameter, ln σ, on four residuals at the MLE of a shared sigma. Its Fisher
    information is 2 per point, so the row-built FIM is 2n where the `hess` AMICI reports — the
    data rows' sres alone — is n. Same construction as
    tests/test_effective_parameter_count.py::test_an_estimated_sigma_carries_its_full_fisher_information.
    """
    rho, n = 3.0, 4
    r = np.sqrt([1.5, 1.5, 0.5, 0.5]) * [1, -1, 1, -1]  # Σ r² = n
    res = np.concatenate([r, np.full(n, rho)])
    sres = np.concatenate([-r, np.full(n, 1.0 / rho)])[:, None]  # ∂r/∂lnσ = −r, ∂ρ/∂lnσ = 1/ρ
    hess = float((r**2).sum())
    return _RowsObjective(res, sres, [2 * n], np.array([[hess]])), hess


def test_the_diagnosis_inverts_the_row_built_fim_not_the_objectives_hessian(session):
    """REGRESSION: `hess` leaves an ESTIMATED sigma at HALF its Fisher information (AMICI drops the
    term it documents dropping — docs/RATIONALE.md), and se_scaled / fold_uncertainty / the
    correlations / every merge price are read off the INVERSE of this matrix, so each was reported
    against a sigma the data pin twice as tightly as the matrix said. It is also the same matrix
    `effective_parameter_count` divides by — one construction, one evaluation, one answer."""
    from petab_mcp.identifiability import _compute_fim, effective_parameter_count

    obj, hess = _sigma_objective()
    record = _record(
        session, names=("sigma_B",), x=(0.0,), scales=("lin",), lb=(-4.0,), ub=(4.0,), objective=obj
    )

    fim = _compute_fim(record)

    assert fim == pytest.approx(np.array([[2.0 * hess]]))  # 2n, not the n `hess` reports
    scores = obj.res[:4] * obj.sres[:4, 0] + obj.res[4:] * obj.sres[4:, 0]
    assert effective_parameter_count(record.pypesto_problem, [0.0]) == pytest.approx(
        float((scores**2).sum()) / float(fim[0, 0])
    )


def test_the_sigma_residual_flag_is_restored_after_a_diagnosis(session):
    """The diagnosis flips it on the objective the ENGINE simulates through — one pyPESTO problem
    serves the fit and every evaluation (`fitting.estimation_problem`) — so leaving it on would
    double the residual vector of every later simulation."""
    obj, _ = _sigma_objective()
    session.fit_record = _record(
        session, names=("sigma_B",), x=(0.0,), scales=("lin",), lb=(-4.0,), ub=(4.0,), objective=obj
    )

    assert identifiability(session)["fim"]["rank"] == 1

    assert obj.amici_model.flags_seen == [True]
    assert obj.amici_model.sigma_residuals is False


def test_an_objective_with_no_residual_mode_still_gets_a_fim(session):
    """The rows are PREFERRED, not required: the fallbacks stay, in their order, for an objective
    that cannot answer in residual mode at all."""
    from petab_mcp.identifiability import _compute_fim

    hess = np.array([[4.0, 0.0], [0.0, 1.0]])
    assert _compute_fim(_record(session, hess=hess)) == pytest.approx(hess)
    sres = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    assert _compute_fim(_record(session, sres=sres)) == pytest.approx(sres.T @ sres)


# -- merge candidates: which pairs could take ONE SHARED value --------------
def test_merge_cost_is_exact_for_a_quadratic():
    """The statistic is (c@theta)^2 / (2 c@inv(H)@c) with c = e_i - e_j, so for a quadratic objective
    the prediction is not an approximation and can be asserted exactly."""
    import numpy as np

    # H = I, theta = (1, 0): c@theta = 1, c@inv(H)@c = 2 -> cost 1/4
    rep = merge_candidates(np.eye(2), ["a", "b"], [1.0, 0.0])
    assert rep["ties"][0]["dnll"] == 0.25
    assert rep["ties"][0]["move_scaled"] == 0.5  # both meet in the middle of the gap they close
    # H = 2I, theta = (3, 1): c@theta = 2, c@inv(H)@c = 1 -> cost 2
    rep = merge_candidates(2 * np.eye(2), ["a", "b"], [3.0, 1.0])
    assert rep["ties"][0]["dnll"] == 2.0
    # two parameters already equal are free to tie, whatever the curvature
    rep = merge_candidates(np.eye(2) * 7, ["a", "b"], [1.5, 1.5])
    assert rep["ties"][0]["dnll"] == 0.0


def test_merge_candidates_rank_the_cheap_tie_first_and_price_it():
    """A near-collinear pair at nearly equal values is the cheap merge; the expensive one is the pair
    the data pins apart. The BIC price is ln(n)/2 — what dropping one parameter has to beat."""
    import math

    import numpy as np

    H = np.array([[100.0, 99.0, 0.0], [99.0, 100.0, 0.0], [0.0, 0.0, 100.0]])
    theta = [1.0, 1.02, 3.0]  # a,b nearly equal and collinear; c far away
    rep = merge_candidates(H, ["a", "b", "c"], theta, n_data=252)
    assert rep["ties"][0]["parameters"] == ["a", "b"]
    assert rep["parameter_price_nll"] == round(math.log(252) / 2, 3)
    assert rep["ties"][0]["merge_improves_score"] is True  # cheaper than the parameter it drops
    assert rep["ties"][-1]["merge_improves_score"] is False  # the data pins these apart
    assert rep["n_merges_improving_score"] == 1


def test_merge_flag_and_dscore_agree_with_each_other():
    """The row's subject is the MERGE: `merge_improves_score` is true exactly when `dscore` is negative.
    A flag whose sense the reader has to derive gets read backwards — an agent selecting the true
    rows would merge every pair the data separates and skip every free one."""
    import math

    import numpy as np

    # H = I so c@inv(H)@c = 2 and the cost is (theta_a - theta_b)^2 / 4: pick the gap for each side.
    expensive = merge_candidates(np.eye(2), ["a", "b"], [math.sqrt(40.0), 0.0], n_data=252)["ties"][
        0
    ]
    assert expensive["dnll"] == 10.0 and expensive["dscore"] > 0
    assert expensive["merge_improves_score"] is False  # +14.5 bic: do NOT merge

    free = merge_candidates(np.eye(2), ["a", "b"], [math.sqrt(4 * 0.022), 0.0], n_data=252)["ties"][
        0
    ]
    assert free["dnll"] == 0.022 and free["dscore"] < 0
    assert free["merge_improves_score"] is True  # -5.5 bic: merge it


def test_a_singular_fim_prices_its_free_merge_at_zero_and_first():
    """The case the whole report exists for. Where H is singular ALONG the merge direction the data
    never determined it, so tying the pair is FREE — inv(H) diverges there and the cost vanishes.
    A pseudo-inverse inverts that limit (1/lambda -> 0 for the truncated eigenvalue), collapsing the
    denominator to a rounding artifact and pricing the one free merge at ~1e17, ranked LAST."""
    import numpy as np

    # a,b exactly collinear (the rank_deficient state fim_info already reports); c determined. Listed
    # c FIRST so the free merge is the LAST pair enumerated: "ranked first" must be the cost talking,
    # not the parameter order — three rows that all display 0.0 make index order look like a ranking.
    H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    rep = merge_candidates(H, ["c", "a", "b"], [100.0, 1.0, 3.0], n_data=252)
    assert rep["ties"][0]["parameters"] == ["a", "b"]  # ranked FIRST, not last
    assert rep["ties"][0]["dnll"] == 0.0 and rep["ties"][0]["merge_improves_score"] is True
    # tying c to either of them is free too — the flat direction pays for it — but only by moving a
    # parameter the whole 99 there, and that is what ranks the collinear pair above them: among ties
    # the price cannot separate, the writable edit is the one with the smaller move.
    assert rep["ties"][0]["move_scaled"] == 1.0  # half the gap it closes
    assert all(t["dnll"] == 0.0 and t["move_scaled"] > 90 for t in rep["ties"][1:])

    # and with no curvature anywhere every tie is free, not unreportable
    flat = merge_candidates(np.zeros((2, 2)), ["a", "b"], [1.0, 2.0], n_data=252)
    assert flat["ties"][0]["dnll"] == 0.0


def _flat_along(w, lams=(90.0, 30.0, 10.0)):
    """A 4x4 FIM with one EXACT null direction whose overlap with ``e_a - e_b`` is ~``w``: the knob
    that decides how much of the merge the data never determined."""
    raw = np.array([w / 2.0, -w / 2.0, 1.0, 1.0])
    u = raw / np.linalg.norm(raw)
    q, _ = np.linalg.qr(np.column_stack([u, np.eye(4)[:, 1:]]))
    b = q[:, 1:] * np.sign(q[:, 0] @ u)  # an orthonormal basis of everything BUT u
    return (b * np.array(lams)) @ b.T


def test_the_merge_price_is_continuous_as_a_direction_goes_flat():
    """No threshold on an eigenvector component may decide a verdict. Truncating the flat direction
    (a pinv) prices the free merge at ~1e17; truncating the pair's COMPONENT in it instead — testing
    it against any floor — moves the same cliff rather than removing it, so a merge whose honest
    cost is 0 still lands last in the list, flagged do-not-merge, one rounding step away from free."""

    def price(w):
        rep = merge_candidates(_flat_along(w), list("abcd"), [1.0, 3.0, 2.0, 2.5], n_data=252)
        return next(t for t in rep["ties"] if t["parameters"] == ["a", "b"])

    determined = price(0.0)["dnll"]  # c wholly inside what the data pinned down
    assert determined == 18.0
    prices = [price(w)["dnll"] for w in np.geomspace(0.7071, 1e-7, 71)]
    assert prices == sorted(prices)  # less overlap with the flat direction, dearer
    assert prices[0] == 0.0 and prices[-1] == determined  # ...from free to no overlap at all
    assert max(np.diff(prices)) < 3  # no cliff: a tenth of a decade of overlap is no verdict

    # the cheap end of that ramp is cheap because the optimum wanders down the flat direction, and
    # the row says how far: a merge that needs a move of 20000 is not an edit that survives a refit.
    nearly_free = price(1e-4)
    assert nearly_free["merge_improves_score"] is True and nearly_free["move_scaled"] > 1e4
    assert price(0.7071)["move_scaled"] < 5  # ...where a real overlap needs none


def test_merge_candidates_only_offers_ties_within_a_role():
    """Nothing mathematically stops tying a kinetic rate to a noise sigma, and the arithmetic would
    call it free — but it is not a model edit anyone would write. An UNKNOWN role is not a role: two
    parameters missing from the table must not match each other."""
    import numpy as np

    names = ["k1", "k2", "sigma"]
    roles = {"k1": "kinetic", "k2": "kinetic", "sigma": "noise_sigma"}
    rep = merge_candidates(np.eye(3), names, [1.0, 1.0, 1.0], roles=roles)
    assert rep["n_ties_priced"] == 1  # k1=k2 only, not either with sigma
    assert rep["ties"][0]["parameters"] == ["k1", "k2"]

    assert rep["n_ties_skipped"] == {"role_mismatch": 2}  # and it says so, by reason

    # k2 and sigma are both absent from the table: unknown == unknown is not a match, and k1=k2
    # (whose roles cannot be compared) is not offered either. "I cannot tell" is not "they differ".
    partial = merge_candidates(np.eye(3), names, [1.0, 1.0, 1.0], roles={"k1": "kinetic"})
    assert partial["ties"] == [] and partial["n_ties_skipped"] == {"role_unknown": 3}

    # no role table at all: the offers widen, and the payload SAYS so rather than pretending
    off = merge_candidates(np.eye(3), names, [1.0, 1.0, 1.0])
    assert off["n_ties_priced"] == 3 and "role" in off["filters_off"]


def test_merge_candidates_refuse_pairs_they_cannot_price_honestly():
    """Fail closed. Across parameterScales the equality is meaningless (`log10(k_a) == k_b` is not
    an edit anyone writes), and at a bound the quadratic's interior-stationary-point assumption is
    gone, so the cost would be UNDERSTATED and the pair offered as near-free."""
    import numpy as np

    names, roles = ["k_a", "k_b"], {"k_a": "kinetic", "k_b": "kinetic"}
    mixed = merge_candidates(np.eye(2), names, [1.0, 1.0], scales=["log10", "lin"], roles=roles)
    assert mixed["ties"] == [] and mixed["n_ties_skipped"] == {"scale_mismatch": 1}
    same = merge_candidates(np.eye(2), names, [1.0, 1.0], scales=["log10", "log10"], roles=roles)
    assert same["n_ties_priced"] == 1 and same["filters_off"] == ["fixed_tables", "at_bound"]

    unusable = merge_candidates(
        np.eye(2), names, [1.0, 1.0], scales=[float("nan")] * 2, roles=roles
    )
    assert unusable["n_ties_skipped"] == {"scale_unknown": 1}  # unverifiable is not a match either

    pinned = merge_candidates(np.eye(2), names, [1.0, 1.0], at_bound=[True, False], roles=roles)
    assert pinned["ties"] == [] and pinned["n_ties_skipped"] == {"at_bound": 1}


def test_merge_candidates_rank_free_ties_by_cost_not_enumeration_order():
    """Ranking on the rounded number would leave the cheapest merges in whatever order the loop
    happened to visit them, and a cost rounded to 0.0 reads as "the data never determined this"
    when it was 4e-4 — so a positive cost keeps a digit instead of collapsing."""
    import numpy as np

    # H = I: cost is (theta_i - theta_j)^2 / 4, so d=c is the cheapest pair and a=b the dearest,
    # and enumeration order (a,b) first is exactly backwards.
    theta = [0.0, 0.04, 0.0283, 0.02]
    rep = merge_candidates(np.eye(4), ["a", "b", "c", "d"], theta, top_n=6)
    assert [t["parameters"] for t in rep["ties"]][:2] == [["c", "d"], ["b", "c"]]
    assert rep["ties"][-1]["parameters"] == ["a", "b"]
    assert [t["dnll"] for t in rep["ties"]] == [2e-05, 3e-05, 0.0001, 0.0001, 0.0002, 0.0004]


def test_merge_candidates_is_bounded_and_degrades_quietly():
    """It rides in a tool payload, so the list is capped, the JSON stays Inf-free, and a shape it
    cannot use is None rather than an exception — this is advisory next to a fit."""
    import json

    import numpy as np

    rep = merge_candidates(np.eye(8), [f"p{i}" for i in range(8)], list(range(8)), top_n=3)
    assert len(rep["ties"]) == 3 and rep["n_ties_priced"] == 28
    assert merge_candidates(np.eye(1), ["only"], [1.0]) is None  # nothing to tie
    assert merge_candidates(np.eye(2), ["a", "b"], [float("nan"), 1.0]) is None
    # a mis-sized filter table is unusable input like any other, not an IndexError out of the tool
    assert merge_candidates(np.eye(3), list("abc"), [1.0, 2.0, 3.0], scales=["log10"] * 2) is None
    assert merge_candidates(np.eye(3), list("abc"), [1.0, 2.0, 3.0], at_bound=[False]) is None
    assert merge_candidates(np.eye(2), ["a", "b"], [1.0, 2.0], n_data=-5)["ties"]  # no ln of -5
    # curving DOWN is not a minimum, so no pair has a constrained-optimum cost to report
    assert merge_candidates(np.diag([4.0, -4.0]), ["a", "b"], [1.0, 2.0]) is None
    # ...unless by less than counts as data: one inert parameter's rounding suppressed every price
    H = np.diag([4.0, 4.0, -1e-9])
    ties = merge_candidates(H, list("abz"), [1.0, 2.0, 2.0], top_n=9)["ties"]
    assert {tuple(t["parameters"]): t["dnll"] for t in ties}["a", "b"] == 1.0

    # a cost that overflows a double is not a candidate; `Infinity` is not valid strict JSON, and
    # 2*dnll is what goes in dscore — a cost half the double ceiling overflows one line later
    for th in ([1e150, -1e150], [2e104, 0.0]):
        huge = merge_candidates(1e100 * np.eye(2), ["a", "b"], th, n_data=252)
        assert huge["ties"] == [] and huge["n_ties_skipped"] == {"cost_not_finite": 1}
        json.dumps(huge, allow_nan=False)


def test_stats_core_passes_scale_and_at_bound_to_the_merge_report():
    """The filters are only worth anything if the assembly path supplies them: `params_meta`
    carries both at the call site."""
    fim = np.array([[100.0, 99.0], [99.0, 100.0]])
    meta = _meta("a", "b", est_scaled=1.0)
    meta[1]["estimate_scaled"] = 1.02
    assert (
        _identifiability_stats(meta, fim, {}, n_data=252)["merge_candidates"]["n_ties_priced"] == 1
    )

    meta[0]["at_bound"] = True
    pinned = _identifiability_stats(meta, fim, {}, n_data=252)["merge_candidates"]
    assert pinned["ties"] == [] and pinned["n_ties_skipped"] == {"at_bound": 1}

    meta[0]["at_bound"] = False
    meta[0]["scale"] = "lin"
    mixed = _identifiability_stats(meta, fim, {}, n_data=252)["merge_candidates"]
    assert mixed["ties"] == [] and mixed["n_ties_skipped"] == {"scale_mismatch": 1}


def test_roles_are_not_computed_when_there_is_no_fim(session, monkeypatch):
    """merge_candidates is the only consumer of the role table and needs the FIM, so on the
    FIM-less path the whole-model walk would be built and discarded."""
    import petab_mcp.reconcile as reconcile

    calls = []
    monkeypatch.setattr(reconcile, "parameter_roles", lambda *a, **kw: calls.append(1) or {})
    session.fit_record = _record(session, hess=None, sres=None)
    out = identifiability(session)
    assert out["merge_candidates"] is None and calls == []


# -- the merge HINTS: the rows of this diagnosis that ride on every fit result -------------------
def test_merge_hints_are_the_cheapest_ties_bic_would_pay_for():
    """A projection of the diagnosis, never a second statistic — so the hints and the section can
    never name different pairs at the same optimum."""
    from petab_mcp.identifiability import merge_hints

    fim = np.array([[1e4, 1e4 - 1e-5], [1e4 - 1e-5, 1e4]])  # a near-flat difference direction
    meta = _meta("a", "b", est_scaled=1.0)
    meta[1]["estimate_scaled"] = 1.0001
    diag = _identifiability_stats(meta, fim, {}, n_data=252)
    row = diag["merge_candidates"]["ties"][0]
    assert row["merge_improves_score"] is True

    hints = merge_hints(diag)
    assert hints == [{k: row[k] for k in ("parameters", "dnll", "dscore", "move_scaled")}]
    # `move_scaled` rides along because merge_candidates says the price must be read against it — a
    # near-free tie bought with a move of many decades is a flat direction, not an edit. Everything
    # else stays in the section: this is re-sent in history on every later turn.
    assert set(hints[0]) == {"parameters", "dnll", "dscore", "move_scaled"}


def test_merge_hints_report_every_tie_the_charge_covers_up_to_the_cap():
    """One hint per fit taught an agent to merge ONE pair per refit while the rest of the redundancy
    sat unnamed — and the ties come in groups (a saturated model's jointly-redundant
    parameterisation), so the cheapest alone is an arbitrary member of a set. Cheapest-first, and
    capped because this rides on every fit result and is re-sent in history every later turn."""
    import petab_mcp.identifiability as I

    # Five parameters at one shared value with a near-singular FIM: every pair ties for free, so the
    # ranked list is longer than the cap and the cap is what decides the length.
    k = 5
    fim = np.full((k, k), 1e4) + np.eye(k) * 1e-5
    meta = _meta(*"abcde", est_scaled=1.0)
    diag = _identifiability_stats(meta, fim, {}, n_data=252, top_n=10)
    ties = diag["merge_candidates"]["ties"]
    assert sum(1 for r in ties if r["merge_improves_score"]) > I.MERGE_HINT_LIMIT

    hints = I.merge_hints(diag)
    assert len(hints) == I.MERGE_HINT_LIMIT == 3
    # the section's own ranking, truncated — not a re-ranking, and never a row the charge misses
    assert [h["parameters"] for h in hints] == [
        r["parameters"] for r in ties if r["merge_improves_score"]
    ][: I.MERGE_HINT_LIMIT]
    assert all(h["dscore"] < 0 for h in hints)
    assert I.merge_hints(diag, limit=1) == hints[:1]


def test_merge_hints_are_none_when_nothing_beats_the_charge_or_nothing_is_priced():
    """ABSENCE therefore means "no cheap tie OR no FIM OR every pair filtered" — which is why the
    docs must not sell it as a certificate of parsimony."""
    from petab_mcp.identifiability import merge_hints

    # priced, but the tie costs more than the ln(n)/2 the merged-away parameter would save: two
    # well-determined parameters two decades apart
    dear_meta = _meta("a", "b", est_scaled=1.0)
    dear_meta[1]["estimate_scaled"] = 3.0
    dear = _identifiability_stats(dear_meta, np.diag([4.0, 4.0]), {}, n_data=252)
    dear_ties = dear["merge_candidates"]["ties"]
    assert dear_ties and not any(r["merge_improves_score"] for r in dear_ties)
    assert merge_hints(dear) is None  # None, never [] — an omitted key, not an empty list
    # no FIM -> no priced tie at all
    assert merge_hints(_identifiability_stats(_meta("a", "b"), None, {})) is None
    # ...and every unusable shape is None rather than an exception: this is read on the fit path
    assert merge_hints(None) is None and merge_hints({}) is None
    assert (
        merge_hints({"merge_candidates": {"ties": [{"parameters": ["a", "b"], "dnll": 0.0}]}})
        is None
    )  # no price was computable, so no claim that it beats one


def test_fit_merge_hints_never_raises(session, monkeypatch):
    """The fit path calls this; an advisory that can raise is an advisory that can fail a commit."""
    import petab_mcp.identifiability as I

    session.fit_record = _record(session)
    monkeypatch.setattr(
        I, "identifiability", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    assert I.fit_merge_hints(session) is None


# -- the frozen fit record: what a diagnosis is allowed to read ---------------------------------
def test_only_a_frozen_fit_may_be_diagnosed(session):
    """REGRESSION: the whole module is a local expansion around an optimum — the merge price has no
    gradient term, so off one it gets monotonically CHEAPER (measured: 0.001 nll at the optimum,
    7e-05 at 3x those values) and advertises merges that are not there. With no record there is
    nothing to expand around, and no fallback may reconstruct a problem from live state: that
    reconstruction is what paid a 12.5 s AMICI build to price a model nobody had fitted."""
    import petab_mcp.identifiability as I

    out = identifiability(session)  # nothing fitted in this session
    assert out == {"available": False, "method": "none", "note": I.NO_OPTIMUM_NOTE}
    assert I.fit_merge_hints(session) is None
    assert I.stored_merge_hints(session) is None


def test_the_diagnosed_point_is_the_fits_own_optimum_not_the_live_table(session):
    """REGRESSION (finding 3 of the review): the FIM used to be taken at
    `parameter_df[nominalValue]`, so it was the fit's optimum only while the post-fit write-back
    happened to still be intact. An agent edit to the table must not move the point a diagnosis
    expands around."""
    from petab.v2.C import NOMINAL_VALUE

    from petab_mcp.identifiability import _params_meta

    record = _record(session, x=(0.0, -1.0), hess=np.diag([4.0, 4.0]))
    session.fit_record = record
    before = identifiability(session)["parameters"]

    session.problem.parameter_df.loc["k1", NOMINAL_VALUE] = 42.0  # an edit after the fit
    after = identifiability(session)["parameters"]

    assert after == before
    assert after[0]["estimate"] == pytest.approx(1.0)  # 10**0.0, the FITTED value, not 42.0
    # ...and the point the quadratic is expanded around is the record's, coordinate for coordinate
    assert [p["estimate_scaled"] for p in _params_meta(record)] == [0.0, -1.0]
    # the objective was asked for sensitivities AT that point, not at the edited table's
    assert record.pypesto_problem.objective.calls[0][0] == (0.0, -1.0)


def test_another_structure_in_the_working_state_is_labelled_not_re_priced(session):
    """A restore points the working state at another version's model, so the geometry in hand
    describes a structure that is no longer in front of the agent. The diagnosis then belongs to the
    LAST FIT and says so — re-pricing the current structure would mean building it."""
    import petab_mcp.identifiability as I

    session.fit_record = _record(
        session, hess=np.diag([4.0, 4.0]), structure_hash="another-structure"
    )
    out = identifiability(session)

    assert out["stale"] is True and out["stale_note"] == I.STALE_NOTE
    assert out["available"] is True  # still the honest numbers of that earlier fit
    # ...and nothing rides on the fit RESULT or the score read off another structure's state
    session.simulation = {
        I.STORED_DIAGNOSIS_KEY: {"structure_hash": "another-structure", "diagnosis": out}
    }
    assert I.stored_merge_hints(session) is None
    assert I.fit_merge_hints(session) is None


def test_a_table_only_drift_keeps_the_verdict_and_says_the_table_moved(session):
    """REGRESSION: staleness used to compare `problem_hash` (the model AND the parameter table), so
    the ONE drift an agent can cause inside a session — the de-dup no-op, which re-authors the SAME
    structure with a new starting guess and therefore runs no fit — read as "this describes another
    model". That dropped the merge hint from the score read and switched OFF the parsimony finish
    gate for a rank deficiency the frozen FIM still reported, for the same structure, at HEAD's own
    fit. The structure is what decides; the moved values are reported."""
    import petab_mcp.identifiability as I

    session.fit_record = _record(session, x=(1.0, 1.0001), hess=_NEAR_FLAT)
    undrifted = identifiability(session)
    session.fit_record = _record(
        session, x=(1.0, 1.0001), hess=_NEAR_FLAT, problem_hash="the-fit-before-the-no-op"
    )

    out = identifiability(session)
    assert {k: v for k, v in out.items() if k != "working_table_note"} == undrifted
    assert "stale" not in out
    assert out["working_table_note"] == I.WORKING_TABLE_NOTE
    # ...and the score read still names the tie the fit priced, since HEAD is still that fit
    session.simulation = {
        I.STORED_DIAGNOSIS_KEY: {
            "structure_hash": session.fit_record.structure_hash,
            "diagnosis": out,
        }
    }
    assert [h["parameters"] for h in I.stored_merge_hints(session)] == [["k1", "k2"]]


def test_a_process_that_ran_no_fit_serves_the_verdict_the_fit_stored(session):
    """REGRESSION: a durable RESUME restores HEAD's payload but not the in-memory fit record, so the
    parameter half went dark for the rest of the session — and a finish gate stopped refusing a
    rank-deficient model it refuses in-process. Re-deriving a record there is what the invariant
    forbids: measured on the pre-fix code, a resumed diagnosis paid 19.4 s of AMICI codegen (122 new
    files under the build root, charged to no clock), because a restored model's SBML is serialised
    in a different order and hashes to a module nothing has built."""
    import petab_mcp.identifiability as I

    fitted = identifiability(_fitted(session, x=(1.0, 1.0001), hess=_NEAR_FLAT))
    resumed = _resumed(session, fitted)

    out = identifiability(resumed)
    assert out["available"] is True and "stale" not in out
    assert out["fim"] == fitted["fim"] and out["parameters"] == fitted["parameters"]
    assert [h["parameters"] for h in I.stored_merge_hints(resumed)] == [["k1", "k2"]]
    # ...and a resume onto a DIFFERENT structure is labelled, not re-priced
    resumed.simulation[I.STORED_DIAGNOSIS_KEY]["structure_hash"] = "another-structure"
    assert identifiability(resumed)["stale"] is True
    assert I.stored_merge_hints(resumed) is None


#: A FIM whose DIFFERENCE direction is nearly flat: the state a merge hint exists in (the pair is
#: free to tie) while every standard error stays finite, so a payload built on it is fully populated.
_NEAR_FLAT = np.array([[1e4, 1e4 - 1e-5], [1e4 - 1e-5, 1e4]])


def _fitted(session, **kw):
    """``session`` with a frozen record, as the process that ran the fit holds it."""
    session.fit_record = _record(session, **kw)
    return session


def _resumed(session, diagnosis):
    """A session in the state a RESUMED process is in: HEAD's payload restored (the stored verdict
    with it), no fit record, no engine — the fits happened before this process started."""
    import copy

    from petab_mcp.identifiability import STORED_DIAGNOSIS_KEY

    resumed = copy.copy(session)
    resumed.fit_record = None
    resumed.simulation = {
        "status": "fit",
        STORED_DIAGNOSIS_KEY: {
            "structure_hash": session.fit_record.structure_hash,
            "diagnosis": copy.deepcopy(diagnosis),
        },
    }
    return resumed


def test_a_hierarchical_fits_rank_is_read_against_its_own_dimension(session):
    """The fit's objective inner-solves the sigmas, so the FIM is REDUCED: it has no sigma
    coordinate even though the session counts one in `k`. Every rank statement must therefore be
    made against the FIM's OWN dimension — comparing it with the session's k would read every
    hierarchical fit as rank-deficient and the finish gate would refuse it."""
    from petab.v2.C import ESTIMATE

    df = session.problem.parameter_df
    df.loc["sigma_B", ESTIMATE] = True  # k = 3 for the session...
    assert int(session.problem.n_estimated) == 3
    # ...while the fit's outer problem carries only k1, k2 (sigma_B was inner-solved)
    session.fit_record = _record(session, hess=np.diag([4.0, 4.0]), inner={"sigma_B": "sigma"})

    out = identifiability(session)

    assert out["n_estimated"] == 2 and out["fim"]["n_estimated"] == 2
    assert out["fim"]["rank"] == 2 and out["fim"]["rank_deficient"] is False
    assert [p["id"] for p in out["parameters"]] == ["k1", "k2"]


def test_the_omission_note_names_what_the_fit_solved_and_nothing_else(session):
    """A fit can solve a sigma and search for a scale; the note said no scaling factor was a
    coordinate, beside a FIM that listed one."""
    names = ("k1", "scale_B")
    session.fit_record = _record(session, names=names, hess=np.eye(2), inner={"sigma_B": "sigma"})
    out = identifiability(session)
    assert [p["id"] for p in out["parameters"]] == list(names)
    assert "solved `sigma_B` analytically" in out["inner_parameters_omitted"]
    assert "scal" not in out["inner_parameters_omitted"]

    session.fit_record = _record(session, hess=np.eye(2), inner={"scale_B": "scaling"})
    assert "`scale_B`" in (note := identifiability(session)["inner_parameters_omitted"])
    assert "in a flat direction, without its partner" in note

    session.fit_record = _record(session, hess=np.eye(2))
    assert "inner_parameters_omitted" not in identifiability(session)


def test_merge_candidates_offer_only_ties_an_edit_can_make():
    """PEtab-MCP#283: a sweep's hints offered `sd_Cer_obs = sd_Sphinga_obs` (a sigma the fit solves
    analytically) and ties of shipped offsets the model never reads; agents spent calls on them and
    argued about them at the finish. A pair with a member only the fixed tables name is skipped,
    counted by why, and an absent table says the filter is off."""
    names = ["k1", "k2", "sd_a", "sd_b", "off_a", "off_b"]
    fixed = {
        "sd_a": "solved_analytically",
        "sd_b": "solved_analytically",
        "off_a": "measurement_tables_only",
        "off_b": "measurement_tables_only",
    }
    rep = merge_candidates(np.eye(6), names, [1.0] * 6, fixed_tables=fixed)
    assert [t["parameters"] for t in rep["ties"]] == [["k1", "k2"]]
    assert rep["n_ties_skipped"] == {"measurement_tables_only": 5, "solved_analytically": 9}
    assert "fixed_tables" in merge_candidates(np.eye(2), ["k1", "k2"], [1.0, 1.0])["filters_off"]

    # one the tables read as well as the model is listed first, the member a tie keeps; of two
    # such, either renamed away leaves the tables reading its old name
    both = {"k1": "tables_read_it_too", "k3": "tables_read_it_too"}
    rep = merge_candidates(np.eye(3), ["k1", "k2", "k3"], [1.0] * 3, fixed_tables=both)
    assert [t["parameters"] for t in rep["ties"]] == [["k1", "k2"], ["k3", "k2"]]
    assert rep["n_ties_skipped"] == {"tables_read_it_too": 1}


def _tied_diagnosis(a="a", b="b", gap=1e-4):
    """Two parameters the FIM cannot tell apart, ``gap`` apart on the log10 scale: a free tie."""
    meta = _meta(a, b, est_scaled=1.0)
    meta[1]["estimate_scaled"] = 1.0 + gap
    return _identifiability_stats(meta, np.full((2, 2), 1e4) + np.eye(2) * 1e-5, {}, n_data=252)


#: A source whose `A` and `B` start at literals, and the model its reconcile mints `A_init` and
#: `B_init` into (`B` in amounts over a volume): neither name is in the text a `model_edits` op
#: applies to.
_SOURCE = """model m
  compartment c = 2;
  species A in c, B in c, C in c;
  A = 1; B = 3; C = X0; X0 = 0.3; k1 = 1; k2 = 1;
  r1: A -> B; k1*A;
  r2: B -> C; k2*B;
end
"""
_MINTED = _SOURCE.replace("A = 1; B = 3;", "A = A_init; B = B_init / c; A_init = 1; B_init = 3;")


def _sbml(antimony):
    from petab.v2.models.sbml_model import SbmlModel

    return SbmlModel.from_antimony(antimony).sbml_model


def test_a_merge_hint_names_the_rename_that_takes_it():
    """PEtab-MCP#283: nothing said `rename` merges two parameters in one op, so blasi agents retyped
    rate laws and lost a constant doing so. On a server whose `make_changes` takes `model_edits`
    each hint carries the ops; the statements route has none to name."""
    from petab_mcp.identifiability import merge_hints

    diag = _tied_diagnosis("k1", "k2")
    (hint,) = merge_hints(diag, model=(_SOURCE, _sbml(_MINTED)))
    assert hint["take"] == [{"op": "rename", "old": "k2", "new": "k1"}]
    assert "take" not in merge_hints(diag)[0]


@pytest.mark.parametrize(
    "keep, drop, ops",
    [
        # a minted member is in no text to rename: its species starts at the other, through the
        # minted assignment's own formula
        ("X0", "B_init", [{"op": "set_initial", "id": "B", "antimony": "X0 / c"}]),
        # ...and no text may take a minted name while its species starts at a literal: the
        # written member keeps its value instead
        ("A_init", "X0", [{"op": "set_initial", "id": "A", "antimony": "X0"}]),
        # of two minted members, the kept one's species is written to start at it by name first
        (
            "A_init",
            "B_init",
            [
                {"op": "set_initial", "id": "A", "antimony": "A_init"},
                {"op": "set_initial", "id": "B", "antimony": "A_init / c"},
            ],
        ),
        ("k1", "nowhere", None),
    ],
)
def test_a_minted_initial_value_is_tied_by_set_initial(keep, drop, ops):
    """PEtab-MCP#336: hints on reconcile-minted `<species>_init` rows offered a `rename` that
    fails one way ("does not occur in the model") and is refused the other ("the name the
    reconcile gives species ..."). Boehm agents spent four refused calls on each."""
    from petab_mcp.identifiability import tie_ops

    assert tie_ops(keep, drop, _SOURCE, _sbml(_MINTED)) == ops


def test_a_merge_hint_says_which_fit_priced_it_and_when_its_move_is_too_far():
    """PEtab-MCP#336: blasi ties that moved 2-3 decades realised +4 to +12 nll against prices of
    0.05-2.5, and alkan applied v23's prices to v22. A hint carries the version that priced it and
    marks a move of a decade or more."""
    from petab_mcp.identifiability import merge_hints

    (near,) = merge_hints(_tied_diagnosis(), version=7)
    assert near["priced_at_version"] == 7 and "price_unreliable" not in near
    diag = _tied_diagnosis()
    diag["merge_candidates"]["ties"][0]["move_scaled"] = 2.5
    (far,) = merge_hints(diag)
    assert far["price_unreliable"] is True and "priced_at_version" not in far


def test_a_tie_its_base_gives_no_merge_hint_is_warned(session, monkeypatch):
    """PEtab-MCP#336: deepseek alkan applied the hints v23 priced to v22 and lost 30.7 bic. A
    `model_edits` tie that the base version's own fit does not hint is warned, naming the base."""
    import petab_mcp.identifiability as I

    hinted: dict[int, list] = {}
    monkeypatch.setattr(I, "version_merge_hints", lambda _prov, v: hinted.get(v, []))
    monkeypatch.setattr(type(session.provenance), "current_version", property(lambda _s: 4))
    tie = [{"op": "rename", "old": "k2", "new": "k1"}]
    (warning,) = I.unhinted_ties(session, tie, 4)
    assert warning.startswith(I.UNHINTED_TIE) and "v4," in warning and "`k1` and `k2`" in warning
    hinted[4] = [{"parameters": ["k1", "k2"]}]
    assert I.unhinted_ties(session, tie, 4) == []
    # a rename onto a fresh name ties nothing, and no version yet has no hints to miss
    assert I.unhinted_ties(session, [{"op": "rename", "old": "k2", "new": "k9"}], 4) == []
    assert I.unhinted_ties(session, tie, -1) == []
