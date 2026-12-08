"""``get_gradient`` and a real fit at ``fit_settings`` of its own (needs AMICI): the objective and
its sensitivities at a chosen point of the last fit, a failed one included, and a fit at loosened
tolerances scored at the server's."""

from __future__ import annotations

import asyncio

import pytest

from petab_mcp import fit_settings as F
from petab_mcp import fitting
from petab_mcp import gradients as G
from petab_mcp import operations as O
from petab_mcp.errors import ModelUpdateError, ValidationError
from petab_mcp.references import StubReferenceResolver
from petab_mcp.server import create_server

_LOOSE = {"rtol": 1e-4, "atol": 1e-6, "warm_start_fraction": 0.0, "max_iterations": 50}


def test_a_loosened_fit_is_recorded_and_scored_at_the_servers_tolerances(fit_session):
    """Tolerances change the objective, so a version fitted at the caller's must still be ranked on
    the server's, or ΔBIC against every other version stops being a comparison."""
    sess = fit_session
    problem, _ = fitting.estimation_problem(sess, sess.engine)
    server = F.current_tolerances(problem)
    out = sess.fit(n_starts=2, fit_settings=_LOOSE)
    assert out["committed"] is True
    assert out["fit_settings"] == {**_LOOSE, "warm_start_fraction": 0.0}
    assert sess.provenance.get_meta(out["version"])["fit_settings"] == out["fit_settings"]
    assert out["neg_log_likelihood_at_fit_tolerances"] is not None
    # Put back before the re-score, on the problem every later evaluation shares.
    assert F.current_tolerances(fitting.estimation_problem(sess, sess.engine)[0]) == server
    rescored = sess.engine.residuals(solve_inner=True)["neg_log_likelihood"]
    # The two differ by ~5e-5 on the toy; two evaluations of one point by ~2e-8.
    assert out["neg_log_likelihood"] == pytest.approx(rescored, abs=1e-6)
    assert out["neg_log_likelihood_at_fit_tolerances"] != pytest.approx(rescored, abs=1e-6)
    assert fitting.fit_summary(sess, sess.engine)["fit_settings"] == out["fit_settings"]


def test_a_fit_at_the_defaults_carries_no_settings(fit_session):
    out = fit_session.fit(n_starts=2)
    assert "fit_settings" not in out and "neg_log_likelihood_at_fit_tolerances" not in out
    assert "fit_settings" not in fit_session.provenance.get_meta(out["version"])


def test_only_a_refit_at_the_same_settings_is_a_no_op(fit_session):
    sess = fit_session
    assert sess.fit(n_starts=2)["committed"] is True
    assert sess.fit(n_starts=2).get("no_change") is True
    assert sess.fit(n_starts=2, fit_settings={"warm_start_fraction": 0})["committed"] is True
    assert sess.fit(n_starts=2, fit_settings={"warm_start_fraction": 0}).get("no_change") is True


def test_the_gradient_at_the_optimum_vanishes_and_its_sensitivities_agree(fit_session):
    sess = fit_session
    out = sess.fit(n_starts=2)
    probe = sess.gradient_probe
    assert probe.version == out["version"]
    at = G.evaluate(probe, finite_differences=True)
    assert at["fit"] == {"version": out["version"], "committed": True}
    assert at["non_finite"] == [] and "simulation_failures" not in at
    assert at["projected_gradient_norm"] < 1e-2
    assert at["finite_differences"]["n_agree"] == at["n_parameters"] == 2
    away = G.evaluate(probe, at="values", values={"k1": 0.05})
    assert away["gradient_norm"] > 1 and away["point"] == "the fit's optimum, with k1 set"
    began = G.evaluate(probe, at="start_begin", start=1)
    assert began["point"].startswith("start 1 (")


@pytest.mark.parametrize(
    "kwargs, said",
    [
        ({"at": "start_end"}, "needs `start`"),
        ({"at": "start_end", "start": 9}, "`start` must be from 0 to 1"),
        ({"at": "values"}, "needs `values`"),
        ({"at": "values", "values": {"nope": 1.0}}, "not an outer estimated parameter"),
        ({"at": "values", "values": {"k1": -1.0}}, "must be a finite number > 0"),
        ({"at": "anywhere"}, "`at` must be one of"),
    ],
)
def test_a_point_that_does_not_exist_is_refused(fit_session, kwargs, said):
    fit_session.fit(n_starts=2)
    with pytest.raises(ValidationError, match=said):
        G.evaluate(fit_session.gradient_probe, **kwargs)


_NAN_EVERYWHERE = """model conversion_reaction
  compartment compartment_ = 1;
  species A in compartment_, B in compartment_;
  A = 1; B = 0;
  k1 = 0.5; k2 = 0.1;
  r1: A => B; k1 * sqrt(A - 2);
  r2: B => A; k2 * B;
end
"""


def test_a_fit_whose_every_start_failed_can_still_be_inspected(fit_session):
    """Such a fit is reverted with its edit, so no version holds its objective: the probe is the
    one place left to see where its starts failed."""
    sess = fit_session
    sess.fit(n_starts=2)
    O.set_model(sess, _NAN_EVERYWHERE, justification="a rate that is never a number")
    with pytest.raises(ModelUpdateError, match="every multistart failed"):
        sess.fit(n_starts=2)
    probe = sess.gradient_probe
    assert probe.version is None and probe.optimum is None
    with pytest.raises(ValidationError, match="reached no optimum"):
        G.evaluate(probe)
    began = G.evaluate(probe, at="start_begin", start=0)
    assert began["fit"]["committed"] is False
    assert (
        began["simulation_failures"] or began["non_finite"] or began["neg_log_likelihood"] is None
    )


def _call(mcp, name, args):
    return asyncio.run(mcp.call_tool(name, args)).structured_content


def test_bad_fit_settings_are_refused_before_anything_applies(yaml_path, tmp_path):
    mcp = create_server(
        yaml_path,
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
        auto_fit=False,
    )
    out = _call(mcp, "make_changes", {"justification": "x", "fit_settings": {"rtol": 1.0}})
    assert out["applied"] is False and out["error_cause"] == "fit_settings"
    assert "NOTHING was applied" in out["error"]
    assert _call(mcp, "describe_problem", {})["current_version"] == -1
    assert _call(mcp, "get_gradient", {})["ok"] is False
