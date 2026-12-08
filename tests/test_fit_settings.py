"""Per-fit settings (``make_changes``' ``fit_settings``): their bounds, the de-dup that must not
refuse a refit at other settings, and the rule that a fit at tolerances of its own is scored at the
server's. The pure pieces, without AMICI; a real fit at loosened settings is in
``test_gradients.py``."""

from __future__ import annotations

import numpy as np
import pytest

from petab_mcp import dedup as D
from petab_mcp import fit_settings as F
from petab_mcp import fitting
from petab_mcp.constants import MAX_PER_START_TIMEOUT_FACTOR
from petab_mcp.errors import ValidationError


def test_no_settings_are_the_defaults():
    assert F.parse(None, 180.0) is F.DEFAULT
    assert F.parse({}, 180.0).record() == {}


def test_settings_parse_to_their_record():
    s = F.parse(
        {"rtol": 1e-6, "atol": "1e-8", "max_iterations": 500.0, "warm_start_fraction": 0},
        180.0,
    )
    assert s.record() == {
        "rtol": 1e-6,
        "atol": 1e-8,
        "max_iterations": 500,
        "warm_start_fraction": 0.0,
    }
    assert s.tolerances == {"rtol": 1e-6, "atol": 1e-8}
    assert s.timeout(180.0) == 180.0


@pytest.mark.parametrize(
    "raw, said",
    [
        ({"rtol": 1.0}, "fit_settings.rtol must be from"),
        ({"atol": 0}, "fit_settings.atol must be from"),
        ({"rtol_steady_state": float("nan")}, "rtol_steady_state must be from"),
        ({"warm_start_fraction": 1.5}, "warm_start_fraction must be from 0 to 1"),
        ({"max_iterations": 2.5}, "max_iterations must be an integer"),
        ({"max_iterations": True}, "max_iterations must be an integer"),
        ({"per_start_timeout": 1}, "per_start_timeout must be from 5"),
        ({"rtol": "tight"}, "fit_settings.rtol must be a number"),
        ({"tolerance": 1e-6}, "fit_settings has no 'tolerance'"),
        ([1e-6], "fit_settings is an object"),
    ],
)
def test_a_setting_out_of_bounds_is_refused_naming_its_range(raw, said):
    with pytest.raises(ValidationError, match=said):
        F.parse(raw, 180.0)


def test_the_per_start_limit_is_capped_at_a_multiple_of_the_sessions():
    """A client sizes its read timeout to the server's per-start limit, so one fit may raise it
    only so far: the cap follows the session's own limit, not a fixed number."""
    cap = MAX_PER_START_TIMEOUT_FACTOR * 60.0
    assert F.parse({"per_start_timeout": cap}, 60.0).timeout(60.0) == cap
    with pytest.raises(ValidationError, match=f"from 5 to {cap:g}"):
        F.parse({"per_start_timeout": cap + 1}, 60.0)


class _Solver:
    def __init__(self):
        self.held = {stem: 1e-8 for stem in F.TOLERANCE_STEMS.values()}

    def __getattr__(self, name):
        if name.startswith("get_"):
            return lambda: self.held[name[4:]]
        if name.startswith("set_"):
            return lambda v: self.held.__setitem__(name[4:], v)
        raise AttributeError(name)


class _Problem:
    def __init__(self):
        self.objective = type("O", (), {})()
        self.objective.amici_solver = _Solver()


def test_a_fits_tolerances_are_put_back_even_when_it_raises():
    """The fit's problem is the engine's cached one, which every later evaluation of the objective
    (the re-score, a diagnosis, the next fit) shares: tolerances left behind would score every
    later version on a different objective."""
    problem = _Problem()
    held = problem.objective.amici_solver.held
    with pytest.raises(RuntimeError):
        with F.solver_tolerances(problem, F.parse({"rtol": 1e-4, "atol_steady_state": 1e-6}, 180)):
            assert held["relative_tolerance"] == 1e-4
            assert held["absolute_tolerance_steady_state"] == 1e-6
            assert held["absolute_tolerance"] == 1e-8
            raise RuntimeError
    assert set(held.values()) == {1e-8}


def _registry_entry(**over):
    entry = {
        "version": 0,
        "structure_hash": "s",
        "setup": ("setup",),
        "fitted": True,
        "n_starts": 5,
        "fit_settings": {},
        "neg_log_likelihood": 1.0,
        "score": 1.0,
        "criterion": "bic",
    }
    return entry | over


def _decide(registry, settings=None):
    return D.decide(
        structure_hash="s",
        setup=("setup",),
        starts=5,
        max_starts=50,
        head_version=0,
        registry=registry,
        prior_attempts=0,
        settings=settings,
    )


def test_a_refit_at_other_settings_is_not_a_duplicate():
    """The de-dup refuses a model an earlier version already fitted with the same bounds and as
    many starts; a refit whose only change is its fit settings would otherwise be skipped as
    identical, and loosened tolerances could never be tried on a model that failed."""
    assert _decide([_registry_entry()])["action"] == "skip"
    assert _decide([_registry_entry()], {"rtol": 1e-6})["action"] == "proceed"
    assert (
        _decide([_registry_entry(fit_settings={"rtol": 1e-6})], {"rtol": 1e-6})["action"] == "skip"
    )
    assert _decide([_registry_entry(fit_settings={"rtol": 1e-6})])["action"] == "proceed"


def test_a_fit_at_the_defaults_keys_its_loop_guard_as_before():
    """Fits stored before `fit_settings` existed count toward the identical-fit guard under the
    key they always had."""
    import pandas as pd

    df = pd.DataFrame()
    assert D.reauthor_key("s", df, 5) == D.reauthor_key("s", df, 5, {})
    assert D.reauthor_key("s", df, 5) != D.reauthor_key("s", df, 5, {"warm_start_fraction": 0.0})


class _Box:
    x_names = ["a", "b"]
    x_free_indices = [0, 1]
    x_scales = ["log10", "log10"]
    lb = np.array([-3.0, -3.0])
    ub = np.array([3.0, 3.0])


def test_a_warm_start_fraction_of_0_makes_every_start_fresh():
    import pandas as pd
    from petab.v2.C import NOMINAL_VALUE

    df = pd.DataFrame({NOMINAL_VALUE: [1.0, 2.0]}, index=["a", "b"])
    assert len(fitting.warm_start_guesses(_Box(), df, 10)) == 1  # only x0 is a distinct point
    assert fitting.warm_start_guesses(_Box(), df, 10, fraction=0.0).shape == (0, 2)


class _Session:
    class logger:  # noqa: N801 - a stand-in for the session's logger
        info = warning = staticmethod(lambda *a, **k: None)

    problem = None


def test_a_fit_at_its_own_tolerances_is_scored_at_the_servers(monkeypatch):
    """ΔBIC is a comparison only between fits scored on one objective: the optimizer's value at
    loosened tolerances is reported, never ranked."""
    monkeypatch.setattr(fitting, "_sources_breaking_totals", lambda problem: [])
    fit = {"neg_log_likelihood": 10.0, "tolerances": {"rtol": 1e-4}}
    nll, note = fitting._reconcile_objective(_Session(), fit, {"neg_log_likelihood": 10.0000001})
    assert nll == 10.0000001 and note is None
    nll, note = fitting._reconcile_objective(_Session(), fit, {"neg_log_likelihood": 12.0})
    assert nll == 12.0
    assert "scored at the server's tolerances, as every version is, at nll 12" in note
    nll, note = fitting._reconcile_objective(
        _Session(),
        fit,
        {"neg_log_likelihood": None, "n_missing_simulations": 3, "n_expected_points": 9},
    )
    assert nll is None and "This fit is not scored" in note and "rtol=0.0001" in note
