"""``make_changes``: the single editor, and the fit it always runs.

An agent's step budget used to be dominated by a ``set_model -> change_parameters -> fit``
cycle that was almost always one logical action, and each seam was a way to leave work
unscored — an edit nobody fit, an ``n_starts`` on a call that did not fit, a fit of a model
nobody had changed. ``make_changes`` removes the seams: ``antimony`` and/or ``parameters`` in
one transaction, then a fit, in one call. There is no fit-free edit and no standalone fit, so
"applied but never scored" only exists inside a single call, as the failure mode of that call.

The ``antimony``/``parameters`` transaction is tested directly against a ``PetabSession`` (no
engine needed) through the two internal operation functions the tool dispatches to; everything
about the fit is a server-layer concern, so those tests drive the in-process MCP server the way
``test_server.py`` does.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil

import pytest

from pathlib import Path

from conftest import confirmed
from fastmcp.exceptions import ToolError

from petab_mcp import influence
from petab_mcp import operations as O
from petab_mcp import parameters as P
from petab_mcp.constants import DEFAULT_AUTO_FIT_STARTS, MAX_FIT_STARTS_FACTOR
from petab_mcp.errors import ModelUpdateError, ParameterError, PetabMcpError
from petab_mcp.operations import OperationError
from petab_mcp.provenance import STATEMENTS_FORMAT, binding_of
from petab_mcp.references import StubReferenceResolver
from petab_mcp.server import create_server
from petab_mcp.session import PetabSession

YAML_PATH = Path(__file__).parent / "data" / "toy_v2" / "problem.yaml"


_BASE = """model conversion_reaction
  compartment compartment_ = 1;
  species A in compartment_;
  species B in compartment_;
  A = A_init;
  B = B_init;
  A_init = 1.0;
  B_init = 0.0;
  k1 = 0.5;
  k2 = 0.1;
  r1: A => B; k1 * A;
  r2: B => A; k2 * B;
{extra}end
"""


def _antimony(*extra_lines: str) -> str:
    return _BASE.format(extra="".join(f"  {line}\n" for line in extra_lines))


def _records(session):
    return {r["parameterId"]: r for r in P.parameters_to_records(session.problem)}


# -- the re-author + parameters transaction ------------------------------------
def test_a_re_author_and_its_parameters_apply_atomically(session):
    """The re-author AND the bound/scale edits land in ONE edit — one provenance event, one
    pending edit — so the pair costs a single call instead of two."""
    res = O.set_model(
        session,
        _antimony("r3: A => ; k3 * A;"),
        justification="add a degradation step and give its rate a wider box",
        parameters=[
            {"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3},
            {"parameter_id": "sigma_B", "scale": "log10"},
        ],
    )
    assert res["applied"] is True and res["version"] is None
    assert res["staged_edit"]["operation"] == "make_changes"
    # the EDIT half on its own does not fit; the tool layer adds that (see the server tests below)
    assert "fit" not in res and "committed" not in res

    recs = _records(session)
    assert "k3" in recs  # the re-author took
    assert float(recs["k1"]["lowerBound"]) == 1e-3 and float(recs["k1"]["upperBound"]) == 1e3
    assert recs["sigma_B"]["parameterScale"] == "log10"

    edits = [e for e in session.provenance.recent_events() if e["type"] == "edit"]
    assert len(edits) == 1
    # provenance names the TOOL, not the internal function that ran: it is read by the agent,
    # which has only ever called make_changes.
    assert edits[-1]["operation"] == "make_changes"
    # the event records both halves of the change
    assert edits[-1]["args"]["parameters"][0]["parameter_id"] == "k1"
    assert edits[-1]["args"]["antimony_chars"] > 0


def test_a_forks_dropped_parameter_warning_is_against_its_base(session):
    """REGRESSION (#268): a fork's warning compared the re-author against HEAD's table, so it named
    a parameter only HEAD had (lun 14 forked v2 and was told it dropped `KEGF`) and missed one only
    the base estimated."""
    O.set_model(session, _antimony("r3: A => ; k3 * A;"), justification="the base estimates k3")
    base = session.problem.parameter_df.copy()
    O.set_model(session, _antimony("r4: B => ; k4 * B;"), justification="HEAD estimates k4")
    res = O.set_model(
        session, _antimony(), justification="fork the base without k3", restore_parameter_df=base
    )
    assert [w for w in res["warnings"] if "previously-estimated" in w] == [
        "nothing in the model reads previously-estimated parameter(s) `k3` any more, so their "
        "rows and fitted values are gone. If that was unintended, keep a rate law or rule that "
        "reads them."
    ]


def _with_c(c_init: float) -> str:
    """The toy model with a species `C` started at its own `C_init`, declared at ``c_init``."""
    return _antimony(
        "species C in compartment_;", "C = C_init;", f"C_init = {c_init};", "r3: B => C; k1 * B;"
    )


def test_a_start_held_fixed_by_value_is_named(session):
    """REGRESSION (PEtab-MCP#325): a start re-declared at 1 was held fixed with no message, and
    bounds sent for it were taken with none either (bachmann 10, 23). Both edits now say so."""
    res = O.set_model(session, _with_c(1.0), justification="C starts normalised")
    assert [w for w in res["warnings"] if w.startswith("Held FIXED")] == [
        f"Held FIXED, not estimated: `C_init` = 1 (the start of `C`). {O._HELD_FIXED}"
    ]
    bounded = O.set_model(
        session,
        _with_c(1.0),
        justification="box C's start",
        parameters=[{"parameter_id": "C_init", "lower_bound": 0.1, "upper_bound": 10}],
    )
    assert any(w.startswith("`C_init` is FIXED at 1, so the bounds") for w in bounded["warnings"])
    assert not any(w.startswith("Held FIXED") for w in bounded["warnings"])  # not moved again


def test_a_fork_keeps_a_start_its_model_now_fixes(session):
    """REGRESSION (PEtab-MCP#325): a fork restored its base's nominal over a row the reconcile had
    just fixed, so bachmann 10's start re-declared at 1 was simulated fixed at the base's fitted
    79.75, one parameter off k for free."""
    from petab.v2.C import ESTIMATE, NOMINAL_VALUE

    O.set_model(session, _with_c(5.0), justification="C starts at a guess")
    session.problem.parameter_df.loc["C_init", NOMINAL_VALUE] = 79.75  # as the fit leaves it
    base = session.problem.parameter_df.copy()
    O.set_model(
        session, _with_c(1.0), justification="fork: C normalised", restore_parameter_df=base
    )
    row = session.problem.parameter_df.loc["C_init"]
    assert (float(row[NOMINAL_VALUE]), bool(row[ESTIMATE])) == (1.0, False)


def test_a_log_scale_refusal_names_the_kept_fitted_value(session):
    """REGRESSION (PEtab-MCP#325): a kept row's fitted value refused log10 with advice for an
    initial condition, on a rate constant the model re-declared at 0.5 (haiku lucarelli 4)."""
    from petab.v2.C import NOMINAL_VALUE

    O.set_model(session, _antimony("r3: A => ; k3 * A;", "k3 = -0.1;"), justification="k3")
    session.problem.parameter_df.loc["k3", NOMINAL_VALUE] = -0.03  # as the fit leaves it
    with pytest.raises(OperationError) as err:
        O.set_model(
            session,
            _antimony("r3: A => ; k3 * A;", "k3 = 0.5;"),
            justification="k3 on log10",
            parameters=[
                {"parameter_id": "k3", "scale": "log10", "lower_bound": 1e-3, "upper_bound": 10}
            ],
        )
    assert "-0.03 is its row's fitted value, not the 0.5 the model declares" in str(err.value)
    assert "initial-condition" not in str(err.value)


def test_parameters_can_target_a_newly_introduced_parameter(session):
    """The parameter edit runs AFTER the reconcile, so it can bound a symbol this very re-author
    introduced — the whole point of taking both in one call."""
    res = O.set_model(
        session,
        _antimony("r3: A => ; k3 * A;"),
        justification="bound the new degradation rate",
        parameters=[{"parameter_id": "k3", "lower_bound": 1e-4, "upper_bound": 1e1}],
    )
    assert res["applied"] is True
    recs = _records(session)
    assert float(recs["k3"]["lowerBound"]) == 1e-4 and float(recs["k3"]["upperBound"]) == 1e1


def test_a_parameters_rejection_reverts_the_re_author(session):
    """A rejected parameter entry reverts the MODEL too — nothing is half-applied."""
    before_model = session.problem.model.to_sbml_str()
    before_params = _records(session)

    with pytest.raises(OperationError, match="upper bound stays"):
        O.set_model(
            session,
            _antimony("r3: A => ; k3 * A;"),
            justification="bad bound entry",
            parameters=[{"parameter_id": "k1", "lower_bound": 1e3}],
        )

    assert session.problem.model.to_sbml_str() == before_model
    assert _records(session) == before_params
    assert not [e for e in session.provenance.recent_events() if e["type"] == "edit"]


def test_a_parameters_entry_for_a_dropped_parameter_is_rejected(session):
    """An entry naming a parameter the re-author no longer declares fails loudly (the table is
    checked post-reconcile) rather than silently doing nothing."""
    with pytest.raises(ParameterError, match="Unknown parameter id 'k3'"):
        O.set_model(
            session,
            _antimony(),  # the base model has no k3
            justification="bound a parameter that does not exist",
            parameters=[{"parameter_id": "k3", "lower_bound": 1e-4, "upper_bound": 1e1}],
        )
    assert "k3" not in _records(session)


def test_an_unknown_id_names_what_this_calls_model_edits_added_and_removed(session):
    """The refusal read the candidate table alone, so it neither said that the call's own edits
    had dropped the id (deepseek froehlich 53, 54) nor that the near id they had added was one
    `parameters` reaches (fujita 63612603_61, `k_ri` for `kri`) (#337)."""
    renamed = _BASE.replace("k2", "kri").format(extra="")
    with pytest.raises(ParameterError) as exc:
        O.set_model(
            session,
            renamed,
            justification="rename the back rate",
            parameters=[{"parameter_id": "k_ri", "lower_bound": 1e-4, "upper_bound": 1e1}],
        )
    assert "The ids nearest it: ['kri'" in str(exc.value)
    assert "This call's model edits added ['kri']" in str(exc.value)
    with pytest.raises(ParameterError, match=r"'k2'\. This call's model edits removed it"):
        O.set_model(
            session,
            renamed,
            justification="rename the back rate",
            parameters=[{"parameter_id": "k2", "lower_bound": 1e-4, "upper_bound": 1e1}],
        )


def test_a_re_author_without_parameters_edits_only_the_model(session):
    res = O.set_model(session, _antimony(), justification="plain re-author")
    assert res["applied"] is True and res["version"] is None
    edits = [e for e in session.provenance.recent_events() if e["type"] == "edit"]
    assert "parameters" not in edits[-1]["args"]


@pytest.mark.parametrize("empty", [None, []])
def test_empty_parameters_means_no_parameter_edit(session, empty):
    res = O.set_model(session, _antimony(), justification="no parameter edits", parameters=empty)
    assert res["applied"] is True
    assert (
        "parameters"
        not in [e for e in session.provenance.recent_events() if e["type"] == "edit"][-1]["args"]
    )


def test_a_malformed_parameters_argument_is_rejected(session):
    """The rejection names `make_changes`, the only thing the caller can have called — the two
    operation functions are an implementation detail of that one tool."""
    with pytest.raises(OperationError, match="make_changes: 'parameters'"):
        O.set_model(session, _antimony(), justification="x", parameters={"parameter_id": "k1"})


@pytest.mark.parametrize("bad", ["1e-3", True, float("nan"), float("inf")])
def test_a_non_numeric_bound_is_a_clean_rejection(session, bad):
    """Bounds are type-checked during normalization, not left to `update_parameters`' bare
    `float(value)`: a ValueError there is not a PetabMcpError, so it would escape the tool's error
    wrapper as an unstructured MCP failure instead of `applied: false`."""
    with pytest.raises(OperationError):
        O.set_model(
            session,
            _antimony(),
            justification="x",
            parameters=[{"parameter_id": "k1", "lower_bound": bad, "upper_bound": 1e3}],
        )
    assert not [e for e in session.provenance.recent_events() if e["type"] == "edit"]


# -- the fit the tool always runs (server layer) -------------------------------
def _server(tmp_path, auto_fit=False):
    return create_server(
        str(YAML_PATH),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
        auto_fit=auto_fit,
    )


def _call(mcp, name, args):
    return asyncio.run(
        mcp.call_tool(name, args)
    ).structured_content  # ToolResult.structured_content


def _head(mcp):
    """HEAD version + pending-edit state. There is no `current_version` tool — everything it
    returned lives on `describe_problem` (only the version key is named differently)."""
    return _call(mcp, "describe_problem", {})


def _listed(result):
    """FastMCP wraps a list return in {"result": [...]}."""
    return result["result"] if isinstance(result, dict) and "result" in result else result


def test_one_call_produces_exactly_one_version(tmp_path):
    """Re-author + parameters + fit as ONE call: one edit event, one fit event, one version."""
    mcp = _server(tmp_path, auto_fit=True)
    res = _call(
        mcp,
        "make_changes",
        {
            "antimony": _antimony(),
            "justification": "re-author and retune k1, scored in one call",
            "parameters": [{"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3}],
            "n_starts": 2,
        },
    )
    # the fit is the result: flat, not nested, and named as get_fit_summary names it
    assert res["applied"] is True
    assert res["committed"] is True and res["version"] == 0
    assert res["neg_log_likelihood"] is not None and res["bic"] is not None
    assert "fit" not in res
    # and the edit's own bookkeeping is NOT in it — none of it is a score, and all of it would
    # ride on every call into a history nothing prunes
    assert not (
        {
            "reconcile",
            "validation",
            "parameter_diff",
            "initial_conditions",
            "justification",
            "references",
            "operation",
            "staged_edit",
        }
        & set(res)
    )

    head = _head(mcp)
    assert head["current_version"] == 0
    events = _listed(_call(mcp, "get_provenance", {}))
    assert len([e for e in events if e["type"] == "edit"]) == 1
    assert len([e for e in events if e["type"] == "fit"]) == 1
    # the one fit scored the one edit
    assert [e for e in events if e["type"] == "fit"][-1]["n_edits"] == 1
    recs = {r["parameterId"]: r for r in _listed(_call(mcp, "get_parameters", {}))}
    assert float(recs["k1"]["lowerBound"]) == 1e-3


def test_a_parameters_only_call_fits_too(tmp_path):
    """`antimony` is optional: a retuning with no structural change is still a scored version."""
    mcp = _server(tmp_path, auto_fit=True)
    res = _call(
        mcp,
        "make_changes",
        {
            "parameters": [{"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3}],
            "justification": "widen k1 and score it",
            "n_starts": 2,
        },
    )
    assert res["applied"] is True and res["committed"] is True and res["version"] == 0
    assert res["bic"] is not None


def test_a_call_that_changes_nothing_is_rejected_before_it_fits(tmp_path):
    """`antimony`, `model_edits`, `parameters` and `n_starts` are each optional, but not all four:
    with none there is nothing to score, and the call would still spend a multistart fit."""
    mcp = _server(tmp_path, auto_fit=True)
    res = _call(mcp, "make_changes", {"justification": "nothing to do"})
    assert res["applied"] is False
    assert all(arg in res["error"] for arg in ("model_edits", "antimony", "parameters", "n_starts"))
    assert "fit" not in res and "committed" not in res
    assert _head(mcp)["current_version"] == -1


# -- refits (PEtab-MCP#194) ------------------------------------------------------
def _meta(tmp_path, version):
    return json.loads((tmp_path / "prov" / "versions" / f"v{version}" / "meta.json").read_text())


def test_base_version_with_no_edit_refits_that_version(tmp_path):
    """REGRESSION: `base_version` without an edit was refused, so agents carried a bound change on
    a throw-away edit, and some of those dropped inputs or terms (bachmann, fujita). With new
    bounds it refits that version as a new one of its structure, descending from it; with no new
    bounds and no more starts it is that version, and alone it is nothing to do."""
    mcp = _server(tmp_path, auto_fit=True)
    _call(mcp, "make_changes", {"antimony": _antimony(), "justification": "v0", "n_starts": 2})
    extra = {"antimony": _antimony("r3: A => ; k3 * A;"), "justification": "v1", "n_starts": 2}
    assert _call(mcp, "make_changes", extra)["version"] == 1

    same = {"justification": "v0 again", "base_version": 0, "n_starts": 2}
    out = _call(mcp, "make_changes", same)
    assert out["applied"] is False and "identical to v0" in out["error"], out["message"]
    out = _call(mcp, "make_changes", {"justification": "v0 alone", "base_version": 0})
    assert out["applied"] is False and "nothing to do" in out["error"]
    assert _head(mcp)["current_version"] == 1

    wider = [{"parameter_id": "k1", "lower_bound": 1e-4, "upper_bound": 1e4}]
    out = _call(mcp, "make_changes", {**same, "parameters": wider})
    assert out["committed"] is True and out["version"] == 2, out["message"]
    assert _meta(tmp_path, 2)["parent"] == 0
    assert _meta(tmp_path, 2)["structure_hash"] == _meta(tmp_path, 0)["structure_hash"]


def test_a_refit_of_the_current_model_is_ranked_like_any_fit(tmp_path):
    """A refit that clears the new-best bar becomes `best_version`. `n_starts` alone refits too,
    and the same search again is the version it repeats."""
    mcp = _server(tmp_path, auto_fit=True)

    def k1(lb, ub, **call):
        box = [{"parameter_id": "k1", "lower_bound": lb, "upper_bound": ub}]
        return _call(mcp, "make_changes", {"parameters": box, "n_starts": 2, **call})

    k1(1e-3, 2e-3, antimony=_antimony(), justification="k1 boxed in")  # the data need k1 ~ 0.5
    out = k1(1e-3, 1e3, justification="let k1 go")
    assert out["committed"] is True and out["improvement"]["is_new_best"] is True
    assert out["progress"]["best_version"] == 1
    out = _call(mcp, "make_changes", {"justification": "harder", "n_starts": 3})
    assert out["committed"] is True and out["version"] == 2 and out["n_starts"] == 3
    again = {"justification": "as hard again", "n_starts": 3}
    out = confirmed(lambda: _call(mcp, "make_changes", again))
    assert out["no_change"] is True and out["version"] == 2


def test_dedup_skip_reports_no_change(tmp_path):
    """The de-dup still sees the same structure hash: re-authoring the identical structure is a
    no-op, not a second version."""
    mcp = _server(tmp_path, auto_fit=True)
    first = _call(
        mcp, "make_changes", {"antimony": _antimony(), "justification": "initial", "n_starts": 2}
    )
    assert first["committed"] is True and first["version"] == 0

    again = _call(
        mcp,
        "make_changes",
        {"antimony": _antimony(), "justification": "same structure again", "n_starts": 2},
    )
    assert again["applied"] is True  # the edit itself is always cheap
    assert again["committed"] is False
    assert again["no_change"] is True
    assert again["duplicate_of_version"] == 0
    assert again["version"] == 0
    # applied: the change gives version 0's model, and version 0 is the working model
    head = _head(mcp)
    assert head["current_version"] == 0


def _ruled(rate: str) -> str:
    """The toy with r1's rate written the way the statements route writes every rate: an
    assignment rule the rate law multiplies, so the rate law itself never changes."""
    return _antimony(f"k_eff := {rate};").replace("r1: A => B; k1 * A;", "r1: A => B; k_eff * A;")


def _set_rate(rate: str) -> dict:
    return {"op": "set_assignment", "id": "k_eff", "antimony": rate}


def test_a_rate_only_edit_is_fitted_not_deduplicated(tmp_path):
    """REGRESSION: the de-dup's fingerprint hashed each rate law's form, and a rate changed through
    the rule that rate law multiplies left every form as it was. The change came back as a duplicate
    of HEAD and was never fitted."""
    mcp = _server(tmp_path, auto_fit=True)
    first = _call(
        mcp, "make_changes", {"antimony": _ruled("k1"), "justification": "linear", "n_starts": 2}
    )
    assert first["committed"] is True
    res = _call(
        mcp,
        "make_changes",
        {"model_edits": [_set_rate("k1 / (1 + A)")], "justification": "saturating", "n_starts": 2},
    )
    assert res["committed"] is True and res["version"] == 1, res["message"]


def test_a_readout_only_edit_is_fitted_not_deduplicated(tmp_path):
    """The same blind spot for a readout: a `readout_*` mapping is an assignment rule, so a model
    that changed only what the data measure fingerprinted as its predecessor."""
    import shutil

    problem = tmp_path / "problem"
    shutil.copytree(YAML_PATH.parent, problem)
    (problem / "observables.tsv").write_text(
        "observableId\tobservableFormula\tnoiseFormula\nobs_B\treadout_B\tsigma_B\n"
    )
    mcp = create_server(
        str(problem / "problem.yaml"),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
        auto_fit=True,
    )
    first = _call(
        mcp,
        "make_changes",
        {"antimony": _antimony("readout_B := B;"), "justification": "B", "n_starts": 2},
    )
    assert first["committed"] is True, first["message"]
    res = _call(
        mcp,
        "make_changes",
        {
            "model_edits": [{"op": "set_assignment", "id": "readout_B", "antimony": "A + B"}],
            "justification": "the antibody sees A too",
            "n_starts": 2,
        },
    )
    assert res["committed"] is True and res["version"] == 1, res["message"]


def test_a_duplicate_leaves_the_session_as_it_was(tmp_path):
    """REGRESSION: the de-dup no-op kept the change's text and authored values as the working
    model, though no version holds them, so the next edit built on a model nothing had accepted.
    A duplicate now leaves the session on the version it duplicates, exactly as stored."""
    mcp = _server(tmp_path, auto_fit=True)
    _call(mcp, "make_changes", {"antimony": _antimony(), "justification": "v0", "n_starts": 2})
    model = _listed(_call(mcp, "get_model", {"format": "antimony"}))
    parameters = _listed(_call(mcp, "get_parameters", {}))

    # the same equations under another reaction id and another starting value
    renamed = _antimony().replace("r2:", "back:").replace("k1 = 0.5", "k1 = 0.7")
    res = _call(mcp, "make_changes", {"antimony": renamed, "justification": "dup", "n_starts": 2})
    assert res["no_change"] is True and res["duplicate_of_version"] == 0

    assert _listed(_call(mcp, "get_model", {"format": "antimony"})) == model
    assert _listed(_call(mcp, "get_parameters", {})) == parameters
    # ...and the source the next structured edit applies to is version 0's, not the duplicate's
    stale = _call(
        mcp,
        "make_changes",
        {"model_edits": [{"op": "remove_reaction", "id": "back"}], "justification": "x"},
    )
    assert stale["applied"] is False and "back" in stale["error"]


def test_a_revert_to_an_earlier_model_is_refused_as_that_version(tmp_path):
    """REGRESSION: with rates invisible to the fingerprint, going back to an earlier rate was
    refused as a duplicate of HEAD, which holds a different one. The version it returns to stands
    for it, so it is refused naming that version and HEAD stays put; under new bounds it is a new
    search, fitted as a new version."""
    mcp = _server(tmp_path, auto_fit=True)
    _call(mcp, "make_changes", {"antimony": _ruled("k1"), "justification": "v0", "n_starts": 2})
    _call(
        mcp,
        "make_changes",
        {"model_edits": [_set_rate("k1 / (1 + A)")], "justification": "v1", "n_starts": 2},
    )
    back = {"model_edits": [_set_rate("k1")], "justification": "back", "n_starts": 2}
    refused = confirmed(lambda: _call(mcp, "make_changes", back))
    assert refused["applied"] is False and "identical to v0" in refused["error"]
    assert _head(mcp)["current_version"] == 1

    bounds = [{"parameter_id": "k1", "lower_bound": 1e-4, "upper_bound": 1e3}]
    wider = confirmed(lambda: _call(mcp, "make_changes", {**back, "parameters": bounds}))
    assert wider["committed"] is True and wider["version"] == 2, wider["message"]


def test_a_fit_failure_reverts_the_edit(tmp_path, monkeypatch):
    """A change is either scored or gone. An edit that applies and then fails to fit is UNDONE —
    both halves of it, model and parameter table — so the working model is always one a version
    records, and there is never an edit waiting for a fit that no tool can run."""

    def _boom(self, *a, **k):
        raise ModelUpdateError("boom")

    monkeypatch.setattr(PetabSession, "fit", _boom)
    mcp = _server(tmp_path)
    before = {r["parameterId"]: r for r in _listed(_call(mcp, "get_parameters", {}))}

    res = _call(
        mcp,
        "make_changes",
        {
            "antimony": _antimony("r3: A => ; k3 * A;"),
            "justification": "an edit whose fit blows up",
            "parameters": [{"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3}],
        },
    )
    assert res["applied"] is False  # applied, then undone -> not in place
    assert res["committed"] is False and res["version"] == -1
    assert "boom" in res["error"]
    assert "REVERTED" in res["message"]

    # the model AND the bounds are back where they were
    head = _head(mcp)
    assert head["current_version"] == -1
    after = {r["parameterId"]: r for r in _listed(_call(mcp, "get_parameters", {}))}
    assert "k3" not in after
    assert float(after["k1"]["lowerBound"]) == float(before["k1"]["lowerBound"])
    # the failure is logged like any other fit rejection, and the revert is itself in the trace:
    # the edit really did happen, so the append-only log shows edited-then-reverted rather than
    # quietly losing the attempt.
    assert any("boom" in (e.get("message") or "") for e in _listed(_call(mcp, "get_errors", {})))
    events = _listed(_call(mcp, "get_provenance", {}))
    assert [e["type"] for e in events][-2:] == ["edit", "revert"]
    assert "boom" in events[-1]["reason"]


def test_a_refused_fit_forwards_its_own_error_instead_of_prescribing_a_repair(
    tmp_path, monkeypatch
):
    """The identical-structure loop guard lands in the same "not scored" branch as a broken model,
    but its error says the OPPOSITE (stop re-fitting, make a different change). The top-level message
    must forward that rather than tell the agent to repair and re-fit — the agent reads the message
    first, and "re-fit" walks straight back into the loop the guard exists to break."""

    def _refuse(self, *a, **k):
        raise ModelUpdateError(
            "This same model structure has been fit 4 times now. Stop re-fitting it: "
            "make a genuinely different change."
        )

    monkeypatch.setattr(PetabSession, "fit", _refuse)
    mcp = _server(tmp_path)
    res = _call(
        mcp,
        "make_changes",
        {"antimony": _antimony(), "justification": "re-author a seen structure"},
    )

    assert res["applied"] is False and res["committed"] is False
    assert "genuinely different change" in res["message"]  # the refusal's own instruction survives
    assert "repair the model" not in res["message"]
    assert "REVERTED" in res["message"]  # ... and the state is reported


def test_a_rejected_edit_never_fits(tmp_path):
    """A REJECTED edit must not run a fit — the result is the plain rejection shape, with no `fit`
    key to misread."""
    mcp = _server(tmp_path)
    res = _call(
        mcp,
        "make_changes",
        {
            "antimony": _antimony(),
            "justification": "",  # empty justification is rejected
        },
    )
    assert res["applied"] is False and "fit" not in res and "committed" not in res
    assert _head(mcp)["current_version"] == -1


def test_the_multistart_default_and_the_starts_actually_used_are_reported(tmp_path):
    """`n_starts` REPLACES the server's multistart default, so both numbers are exposed rather
    than left to be inferred: `describe_problem.fit_n_starts_default` before the call, and the fit
    result's own `n_starts` after it."""
    mcp = _server(tmp_path, auto_fit=True)
    default = _call(mcp, "describe_problem", {})["fit_n_starts_default"]
    assert default == DEFAULT_AUTO_FIT_STARTS

    # omitted -> the default was used
    res = _call(
        mcp,
        "make_changes",
        {"antimony": _antimony(), "justification": "score with the default starts"},
    )
    assert res["n_starts"] == default
    # ...and how many of them reached the best value (#213), fresh and warm apart (#334)
    split = re.fullmatch(
        r"(\d+)/(\d+) fresh, (\d+)/(\d+) warm \(within 1 nll\)", res["starts_at_best"]
    )
    assert split, res["starts_at_best"]
    fresh, n_fresh, warm, n_warm = map(int, split.groups())
    assert fresh + warm >= 1 and n_fresh + n_warm == default

    # given -> exactly that count, not default + n_starts
    res = _call(
        mcp,
        "make_changes",
        {
            "parameters": [{"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3}],
            "justification": "score with an explicit count",
            "n_starts": default + 2,
        },
    )
    assert res["n_starts"] == default + 2


def test_n_starts_above_the_cap_is_refused_before_the_edit(tmp_path, session):
    """dessauges raised `n_starts` to 8000 a fit, each with 1 start at the best (PEtab-MCP#287):
    the count is capped at MAX_FIT_STARTS_FACTOR times the default, and a call above it is refused
    before its edit applies, naming the cap and why more starts would not help."""
    cap = MAX_FIT_STARTS_FACTOR * DEFAULT_AUTO_FIT_STARTS
    mcp = _server(tmp_path)
    res = _call(
        mcp,
        "make_changes",
        {"antimony": _antimony(), "justification": "fit harder", "n_starts": cap + 1},
    )
    assert res["applied"] is False and _head(mcp)["current_version"] == -1
    assert f"at most {cap}" in res["error"] and "needle" in res["error"]
    # the cap itself is allowed, and it follows the session's own default
    session.auto_fit_starts = 3
    assert session._coerce_n_starts(MAX_FIT_STARTS_FACTOR * 3) == MAX_FIT_STARTS_FACTOR * 3


def test_a_harder_fit_of_an_unchanged_model_is_not_skipped(tmp_path):
    """The structure hash and the setup signature both ignore the multistart count, so a de-dup
    skip would silently return the WEAKER stored metrics for a deliberate "fit harder". A fit with
    more starts than HEAD's is a genuinely different search and must run; the same or fewer is the
    redundant refit the de-dup exists to skip. Re-authoring the identical structure is how a
    caller asks for that harder search now — the edit half is cheap, and the fit is the decision."""
    mcp = _server(tmp_path, auto_fit=True)
    same_model = {"antimony": _antimony(), "justification": "fit this structure"}

    first = _call(mcp, "make_changes", {**same_model, "n_starts": 2})
    assert first["committed"] is True and first["n_starts"] == 2

    # same count -> still the no-op, and it reports the starts its metrics came from
    same = _call(mcp, "make_changes", {**same_model, "n_starts": 2})
    assert same["no_change"] is True and same["n_starts"] == 2

    # more starts -> a real fit, with a warning explaining why it wasn't skipped
    harder = _call(mcp, "make_changes", {**same_model, "n_starts": 4})
    assert harder["committed"] is True and harder["version"] == 1
    assert harder["n_starts"] == 4
    assert any(
        "multistarts against its 2" in m["message"]
        for m in harder["messages"]
        if m["level"] == "warning"
    )

    # fewer starts than the new HEAD -> back to a no-op, not a weaker refit
    weaker = confirmed(lambda: _call(mcp, "make_changes", {**same_model, "n_starts": 3}))
    assert weaker["no_change"] is True and _head(mcp)["current_version"] == 1


def test_a_bad_n_starts_is_rejected_before_the_edit_applies(tmp_path):
    """A bad n_starts is validated at the tool boundary, not inside session.fit: rejecting it only
    after the edit had applied would leave an unscored edit behind for an argument typo. (A
    NON-integer never gets this far — the tool schema's `int | None` rejects it outright; a
    negative one parses fine and is what this guard is for.)"""
    mcp = _server(tmp_path)
    res = _call(
        mcp,
        "make_changes",
        {
            "antimony": _antimony("r3: A => ; k3 * A;"),
            "justification": "a good edit with a typo'd n_starts",
            "n_starts": -1,
        },
    )

    assert res["applied"] is False and "n_starts" in res["error"]
    assert "fit" not in res  # the fit never ran
    head = _head(mcp)
    assert head["current_version"] == -1
    assert "k3" not in {r["parameterId"] for r in _listed(_call(mcp, "get_parameters", {}))}
    # the rejection is auditable, including the refused VALUE, so the log says which argument was
    # wrong rather than only repeating the message
    logged = [
        e for e in _listed(_call(mcp, "get_errors", {})) if "n_starts" in (e.get("message") or "")
    ]
    assert [e["args"] for e in logged] == [{"n_starts": -1}]


def test_a_fit_that_breaks_after_snapshotting_reports_the_new_version(tmp_path, monkeypatch):
    """The crash path `edit_then_fit` degrades runs PAST the version snapshot, which consumes the
    pending edits and advances HEAD. Reverting there would throw away a real version, and telling
    the agent to send the change again would walk it into a de-dup no-op, so this case keeps the
    change and reports where HEAD landed."""
    real_fit = PetabSession.fit

    def _fit_then_break(self, *a, **k):
        real_fit(self, *a, **k)  # snapshots the version
        raise RuntimeError("late boom")  # ... then breaks, as a result-block bug would

    monkeypatch.setattr(PetabSession, "fit", _fit_then_break)
    mcp = _server(tmp_path, auto_fit=True)

    res = _call(
        mcp,
        "make_changes",
        {"antimony": _antimony(), "justification": "fit breaks after the snapshot", "n_starts": 2},
    )

    assert res["applied"] is True and res["committed"] is False
    assert "late boom" in res["error"]
    # HEAD really did advance, so say so instead of claiming the change is unscored
    assert res["version"] == 0 == _head(mcp)["current_version"]
    assert "do NOT re-send" in res["message"] and "REVERTED" not in res["message"]


def test_a_snapshot_that_lands_before_the_failure_is_kept_not_reverted(tmp_path, monkeypatch):
    """A failure after the snapshot must not throw the version away: HEAD decides whether the
    change was scored, and there is no second signal to disagree with it."""

    def _snapshot_then_break(self, *a, **k):
        self._snapshot_version(meta={"fit_status": "fit"}, sim=None)
        raise RuntimeError("provenance write failed")  # ... after the version is on disk

    monkeypatch.setattr(PetabSession, "fit", _snapshot_then_break)
    mcp = _server(tmp_path)

    res = _call(
        mcp,
        "make_changes",
        {
            "antimony": _antimony("r3: A => ; k3 * A;"),
            "justification": "snapshot lands, event log does not",
        },
    )

    assert res["applied"] is True and res["committed"] is False
    assert res["version"] == 0  # HEAD moved, and that is what decides
    assert "do NOT re-send" in res["message"]
    head = _head(mcp)
    # the change is still there — it is the version — and nothing is left flagged unscored
    assert head["current_version"] == 0
    assert "k3" in {r["parameterId"] for r in _listed(_call(mcp, "get_parameters", {}))}


def test_a_fit_crash_is_degraded_to_a_failed_fit(tmp_path, monkeypatch):
    """An UNEXPECTED exception from the fit must not escape as a raw tool error: `run_fit`
    re-raises anything that is not a PetabMcpError, and letting that out would surface the call as
    a transport-level failure rather than a result the agent can read. It is degraded to a failed
    fit — which then takes the same revert path as any other."""

    def _crash(self, *a, **k):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(PetabSession, "fit", _crash)
    mcp = _server(tmp_path)

    res = _call(
        mcp,
        "make_changes",
        {"antimony": _antimony("r3: A => ; k3 * A;"), "justification": "an edit whose fit crashes"},
    )
    assert res["applied"] is False and res["committed"] is False
    assert "kaboom" in res["error"]
    head = _head(mcp)
    assert head["current_version"] == -1


def test_there_is_no_way_to_edit_without_fitting(tmp_path):
    """The invariant the collapse buys, asserted directly: EVERY call carries a committed verdict
    and leaves the working model EQUAL to a stored version — whether it succeeds, is rejected
    before it applies, or applies and is then reverted. A future `fit=false`-shaped escape hatch —
    an argument, a default, a second tool — brings back the state this removed, an edit nobody
    scored.

    Checked by comparing the LIVE model against HEAD's stored model."""
    mcp = _server(tmp_path)
    for args in (
        {"antimony": _antimony(), "justification": "structural"},
        {
            "parameters": [{"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3}],
            "justification": "bounds only",
        },
        {"antimony": "not antimony at all", "justification": "rejected outright"},
        {"justification": "nothing to change"},
    ):
        res = _call(mcp, "make_changes", args)
        assert "applied" in res, args
        if res["applied"]:
            assert "committed" in res, args
        # ...and the working model IS a stored version, not an unscored intermediate state
        head = _call(mcp, "describe_problem", {})["current_version"]
        stored = _call(mcp, "get_version", {"version": head})["model_antimony"]
        assert _call(mcp, "get_model", {})["result"] == stored, args


# -- the message stack ---------------------------------------------------------


def test_the_message_stack_carries_the_edit_and_the_fit_together(tmp_path):
    """One call runs two steps that can each warn, and they used to report through different
    channels — the edit's advisories into a flat `warnings`, a failure into `error`. `messages` is
    the single ordered stack: every entry tagged with its level and the step it came from, and no
    flat copy beside it to drift from it."""
    mcp = _server(tmp_path, auto_fit=True)
    _call(mcp, "make_changes", {"antimony": _antimony(), "justification": "initial", "n_starts": 2})
    # A re-author that drops a previously-estimated parameter warns — the edit half's advisory.
    res = _call(
        mcp,
        "make_changes",
        {
            "antimony": _BASE.format(extra="")
            .replace("  k2 = 0.1;\n", "")
            .replace("  r2: B => A; k2 * B;\n", ""),
            "justification": "drop the reverse reaction",
            "n_starts": 2,
        },
    )

    stack = res["messages"]
    assert all({"level", "source", "message"} <= set(m) for m in stack)
    assert all(m["level"] in ("error", "warning") for m in stack)
    assert any(m["source"] == "edit" and "k2" in m["message"] for m in stack), stack
    # `warnings` is deliberately ABSENT from the payload: the stack is the only channel, so there
    # is no flat copy of the warning texts to drift from it.
    assert "warnings" not in res
    assert [m["message"] for m in stack if m["level"] == "warning"]


def test_a_rejected_change_reports_the_error_on_the_stack(tmp_path):
    """A rejection is an `error` entry, sourced to the step that produced it — so a caller reads
    one place whether the call warned, failed, or both."""
    mcp = _server(tmp_path, auto_fit=True)
    res = _call(mcp, "make_changes", {"justification": "nothing to do"})
    assert res["applied"] is False
    assert [(m["level"], m["source"]) for m in res["messages"]] == [("error", "make_changes")]
    assert res["messages"][0]["message"] == res["error"]


def test_a_failed_fit_puts_its_error_on_the_stack(tmp_path, monkeypatch):
    """The fit half's failure is sourced to `fit`, next to whatever the edit half already said."""

    def _boom(self, *a, **k):
        raise ModelUpdateError("boom")

    monkeypatch.setattr(PetabSession, "fit", _boom)
    mcp = _server(tmp_path)
    res = _call(
        mcp,
        "make_changes",
        {"antimony": _antimony("r3: A => ; k3 * A;"), "justification": "an edit whose fit fails"},
    )
    assert res["applied"] is False
    errors = [m for m in res["messages"] if m["level"] == "error"]
    assert [m["source"] for m in errors] == ["fit"]
    assert "boom" in errors[0]["message"]


# -- empty models --------------------------------------------------------------


def test_a_model_with_no_dynamics_is_rejected(tmp_path):
    """Nothing to simulate is nothing to score — and an empty model segfaults AMICI's importer,
    a crash no caller can catch. Refused before it can be committed."""
    mcp = _server(tmp_path, auto_fit=True)
    res = _call(
        mcp,
        "make_changes",
        {
            "antimony": "model m\n  species A;\n  A = 1;\nend",
            "justification": "declare a species but no reaction",
        },
    )
    assert res["applied"] is False
    assert "no DYNAMICS" in res["error"]
    assert any(m["level"] == "error" for m in res["messages"])
    # ...and the working model is untouched
    head = _head(mcp)
    assert head["current_version"] == -1 and head["model_authored"] is True


def test_the_single_editor_carries_the_whole_change(tmp_path):
    """An agent is told ONE call can author the model, set bounds, and score the result.

    That used to be a claim about two schemas agreeing — and it was false: `change_parameters`
    took `changes=` while `set_model` took `parameters=`, so an agent acting on it sent the
    wrong kwarg and lost a step to a tool-arg rejection. Collapsing the editors removes the class
    of bug rather than re-pinning it: there is one schema, so there is nothing to diverge. What is
    left to assert is that the one schema really carries every part of the promise — and that no
    `fit` flag came back, since fitting is unconditional now and an optional flag would let the
    two halves come apart again.
    """
    mcp = create_server(
        str(Path(__file__).parent / "data" / "toy_v2" / "problem.yaml"),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
    )
    got = {
        t.name: set(t.parameters.get("properties") or {}) for t in asyncio.run(mcp.list_tools())
    }["make_changes"]
    # The BASELINE promise, always present: author the model, set bounds, justify, cite, score.
    core = {"antimony", "parameters", "justification", "references", "n_starts"}
    assert core <= got, f"the one editor dropped part of its promise: {sorted(core - got)}"
    # Plus the structured model route, and EXACTLY that — a stray optional argument here is how
    # the two halves of the promise came apart before.
    extra = {"model_edits", "base_version"}
    assert got == core | extra, f"unexpected make_changes args: {sorted(got - (core | extra))}"
    # and NO fit flag: fitting is unconditional, and an optional flag would let a change be
    # committed without a score.
    assert not ({"fit", "do_fit", "skip_fit", "refit"} & got)


# -- the `statements` route ------------------------------------------------------
# The toy's two species as the entity map binds them; ``{extra}`` splices more entries.
_BASE_ENTITY_MAP = '{{"A": {{"name": "A"}}, "B": {{"name": "B"}}{extra}}}'


def _statement_row(type_="PopulationTransition"):
    """A becoming B as a JSON row, its prefix `conv`: the statement, its binding given apart."""
    return {
        "statement": {"type": type_, "source": {"name": "A"}, "target": {"name": "B"}},
        "prefix": "conv",
    }


def _statements_server(tmp_path, extra="", yaml_path=YAML_PATH):
    entity_map = tmp_path / "entities.json"
    entity_map.write_text(_BASE_ENTITY_MAP.format(extra=extra))
    return create_server(
        str(yaml_path),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
        auto_fit=False,
        entity_map=str(entity_map),
    )


def _make_changes_schema(mcp):
    tools = asyncio.run(mcp.list_tools())
    return next(t for t in tools if t.name == "make_changes").parameters["properties"]


def test_statements_route_exists_only_with_an_entity_map(tmp_path):
    """Without a map nothing binds a statement-built model to the observables, so offering the
    route would offer a call that always fails."""
    assert "statements" not in _make_changes_schema(_server(tmp_path / "plain"))
    assert "statements" in _make_changes_schema(_statements_server(tmp_path))


def _description(mcp):
    tools = asyncio.run(mcp.list_tools())
    return next(t for t in tools if t.name == "make_changes").description


def test_the_routes_text_names_statements_only_where_it_is_offered(tmp_path):
    """It required one of `antimony` / `model_edits` / `parameters` on a server whose third
    route is `statements`; without the route the description is the one it was before."""
    from petab_mcp.progress_signals import render
    from petab_mcp.server import _MAKE_CHANGES_DOC

    assert _description(_server(tmp_path / "plain")) == render(_MAKE_CHANGES_DOC, True)
    required = _description(_statements_server(tmp_path)).split("at least one of ")[1]
    assert "`statements`" in required.split(" is required.")[0]


def test_an_entity_map_documents_and_accepts_no_text_route(tmp_path):
    """A client that builds models from statements alone stripped `antimony`/`model_edits` from
    the schema itself and wrote its own description, so the agent read none of the server's
    (frohlich-lab/PEtab-MCP#40). A server now offers one family of routes, never both: an
    entity map offers `statements` in place of the text routes, with no flag to keep them."""
    mcp = _statements_server(tmp_path)
    args = set(_make_changes_schema(mcp))
    assert "statements" in args and "statement_edits" in args
    assert not {"antimony", "model_edits"} & args
    description = _description(mcp)
    assert "`antimony`" not in description and "`model_edits`" not in description
    assert "`statements` authors the WHOLE model" in description
    with pytest.raises(Exception, match="antimony"):
        asyncio.run(
            mcp.call_tool("make_changes", {"justification": "x", "antimony": _antimony()})
        )


def _agent_facing_text(mcp):
    """Everything a client is shown before it calls anything: the instructions, every tool's
    description and argument schema, and every skill the server lists, in full."""
    import json

    tools = asyncio.run(mcp.list_tools())
    names = {t.name for t in tools}
    listed = _listed(_call(mcp, "list_skills", {})) if "get_skill" in names else []
    return "\n".join(
        [mcp.instructions or ""]
        + [f"{t.description}\n{json.dumps(t.parameters)}" for t in tools]
        + [s["name"] for s in listed]
        + [
            f"{s['description']}\n{_listed(_call(mcp, 'get_skill', {'name': s['name']}))}"
            for s in listed
        ]
    )


def test_no_text_offers_the_statements_route_where_it_does_not_exist(tmp_path):
    """`get_model` offered its 'statements' format on a server without the route, where the
    format exists for no model the server can build."""
    import re

    route = re.compile(r"(?i)\bstatements\b|statement_edits|list_mechanisms|\bindra\b")
    plain = _agent_facing_text(_server(tmp_path / "plain"))
    assert not route.findall(plain), sorted(set(route.findall(plain)))
    assert "statements-grammar" not in plain  # the route's own skill (#193)
    tools = asyncio.run(_statements_server(tmp_path).list_tools())
    assert "'statements'" in next(t for t in tools if t.name == "get_model").description
    with pytest.raises(Exception, match="Unknown model format 'statements'"):
        asyncio.run(_server(tmp_path / "p2").call_tool("get_model", {"format": "statements"}))


def test_the_refusals_name_statements_only_where_it_is_offered(tmp_path):
    """Two routes at once and no route at all were each refused naming `model_edits` and
    `antimony` only, where `statements` was the route."""
    plain, offered = _server(tmp_path / "plain"), _statements_server(tmp_path)

    def error(mcp, args):
        return _call(mcp, "make_changes", {"justification": "x", **args})["error"]

    edits = [{"op": "remove_reaction", "id": "r1"}]
    assert "`statements`" not in error(plain, {"antimony": _antimony(), "model_edits": edits})
    both = {"statements": [_statement_row()], "statement_edits": [{"op": "remove_row", "prefix": "conv"}]}
    said = error(offered, both).split(")", 1)[1]  # past the routes given
    assert "`statements`" in said and "`model_edits`" not in said
    assert "`statements`" not in error(plain, {})
    assert "`statements`" in error(offered, {})


def test_the_types_without_indra_default_are_read_off_the_registry(monkeypatch):
    """The paragraph said every INDRA statement type has `indra_default`; 6 of 50 had none, and a
    row trying one came back a library_gap."""
    from petab_mcp import mechanisms as M
    from petab_mcp.server import _make_changes_statements_doc

    def without():
        doc = _make_changes_statements_doc()
        return doc.split(f" has `{M.INDRA_DEFAULT}`")[0].split("Every INDRA statement type")[1]

    assert "Phosphorylation" not in without()
    monkeypatch.delitem(M.REGISTRY, ("Phosphorylation", M.INDRA_DEFAULT))
    assert "Phosphorylation" in without()


def test_statements_commit_records_what_was_asserted(tmp_path):
    """The row and its Emission are stored beside the generated source: a later ``revise``
    addresses the row, and neither is recoverable from the expanded model."""
    mcp = _statements_server(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {"justification": "A becomes B", "statements": [_statement_row()],
         "bindings": {"conv": "mass_action"}},
    )
    assert out["applied"] is True and out["committed"] is True
    assert "carry no grounding" in out["messages"][0]["message"]
    record = json.loads((tmp_path / "prov" / "versions" / "v0" / "statements.json").read_text())
    # The row is the statement and its binding the maths, kept apart as they were given.
    assert [set(row) for row in record["rows"]] == [{"prefix", "statement"}]
    (key, stored), = record["bindings"].items()
    assert (key, binding_of(stored)) == ("conv", {"policy": "mass_action"})
    assert stored["emission"]["parameters"] == ["conv_k"]
    # What the rows expand to, before and after the reduction, reported and kept with the rows.
    size = {"species": 2, "reactions": 1}
    assert out["network"] == record["network"]
    assert record["network"] == {"before_reduction": size, "after_reduction": size, "split": {}}


def test_ungrounded_agents_are_named_once_per_call(tmp_path):
    """Rows sharing ungrounded agents give one warning naming each agent once, not one per row."""
    mcp = _statements_server(tmp_path)
    back = {
        **_statement_row(),
        "statement": {"type": "PopulationTransition", "source": {"name": "B"}, "target": {"name": "A"}},
        "prefix": "back",
    }
    out = _call(
        mcp,
        "make_changes",
        {"justification": "A and B interconvert", "statements": [back, _statement_row()],
         "bindings": {"back": "mass_action", "conv": "mass_action"}},
    )
    assert out["applied"] is True, out
    assert [m["message"] for m in out["messages"] if "grounding" in m["message"]] == [
        "`statements` agents carry no grounding: B, A."
    ]


def test_a_warning_the_last_version_carried_is_not_sent_again(tmp_path):
    """#190: the grounding warning named ~20 species on every edit of a long session. A repeat
    names the version whose result carried it in full; a warning that skipped a commit comes back
    whole, since the version named must have a result that carries it."""
    mcp = _statements_server(tmp_path)
    back = {
        **_statement_row(),
        "statement": {"type": "PopulationTransition", "source": {"name": "B"}, "target": {"name": "A"}},
        "prefix": "back",
    }

    def commit(rows, bindings):
        out = _call(mcp, "make_changes", {"justification": "x", "statements": rows, "bindings": bindings})
        assert out["committed"] is True, out
        return [m["message"] for m in out["messages"] if m["source"] == "edit"]

    grounding = "`statements` agents carry no grounding: A, B."
    assert grounding in commit([_statement_row()], {"conv": "mass_action"})
    one = {"conv": "mass_action", "back": "mass_action"}
    assert commit([_statement_row(), back], one) == [
        "1 warning(s) unchanged since version 0.",
        "New estimated parameter(s): `back_k`.",  # PEtab-MCP#286
    ]
    shared = {"conv": "mass_action k=k_ab", "back": "mass_action k=k_ab"}
    said = commit([_statement_row(), back], shared)
    assert "1 warning(s) unchanged since version 0." in said and grounding not in said


def test_a_pruned_species_leaves_the_stored_source_and_is_reported_once(tmp_path):
    """fontaine 100's `G1`, `G2`: the stored source still declared them, so every later edit
    pruned them again, and the fold of that warning named nothing, 23 times (PEtab-MCP#328)."""
    mcp = _server(tmp_path)
    unread = _antimony("species C in compartment_;", "C = 2;")
    v0 = _call(mcp, "make_changes", {"antimony": unread, "justification": "C, read by nothing"})
    assert any(
        m["message"].startswith("Removed species") and "`C`" in m["message"] for m in v0["messages"]
    ), v0["messages"]
    assert not re.search(r"\bC\b", _call(mcp, "get_model", {"version": 0})["result"])
    # The next structured edit applies to that built model, which has nothing left to prune.
    edit = [{"op": "set_rate_law", "id": "r2", "antimony": "k2 * B * B"}]
    v1 = _call(mcp, "make_changes", {"model_edits": edit, "justification": "r2 is bimolecular"})
    assert v1["committed"] is True, v1
    assert [m for m in v1["messages"] if m["source"] == "edit"] == []


def test_a_rename_merge_leaves_one_declaration_in_what_get_model_serves(tmp_path):
    """oliveira 57: `get_model(version=18)` served `beta_asy` declared three times, one per
    merge (PEtab-MCP#328). It serves the built model now, which declares each name once."""
    mcp = _server(tmp_path)
    _call(mcp, "make_changes", {"antimony": _antimony(), "justification": "v0"})
    tie = [{"op": "rename", "old": "k2", "new": "k1"}]
    v1 = _call(mcp, "make_changes", {"model_edits": tie, "justification": "one rate"})
    assert v1["committed"] is True, v1
    shown = _call(mcp, "get_model", {"version": v1["version"]})["result"]
    assert len(re.findall(r"(?<![\w.])k1\s*=(?![>=])", shown)) == 1, shown
    assert shown == _call(mcp, "get_version", {"version": v1["version"]})["model_antimony"]


def test_a_fork_folds_against_its_base_not_the_last_commit(tmp_path):
    """crauste 33: a `base_version=6` edit was told its warning was "unchanged since version 7",
    a sibling it does not descend from (PEtab-MCP#328). A fork of v0 gets whole what v0 did not
    carry, however recently a sibling did."""
    mcp = _server(tmp_path)
    _call(mcp, "make_changes", {"antimony": _antimony(), "justification": "v0"})
    dead = ("species C in compartment_;", "C = 0;", "k3 = 0.2;", "r3: A => B; k3 * A * C;")
    v1 = _call(mcp, "make_changes", {"antimony": _antimony(*dead), "justification": "C gates r3"})
    (lint,) = [m for m in v1["messages"] if m["source"] == "validation"]
    fork = _antimony(*dead, "r4: B => ; k4 * B;")
    v2 = _call(
        mcp, "make_changes", {"antimony": fork, "base_version": 0, "justification": "C, and r4"}
    )
    assert v2["committed"] is True, v2
    assert lint in v2["messages"], v2["messages"]


def test_a_folded_warning_is_kept_whole_in_its_version(tmp_path):
    """A version's meta keeps every warning its change and lint gave, as its result carried them
    before the fold. bachmann 77's dead `pSTAT5n` was a count in every result from v8 on, and the
    best model, v10, kept it (PEtab-MCP#286): `get_version` is where a client reads it whole."""
    mcp = _server(tmp_path)
    dead = _antimony("species C in compartment_;", "C = 0;", "k3 = 0.2;", "r3: A => B; k3 * A * C;")
    first = _call(mcp, "make_changes", {"antimony": dead, "justification": "C gates r3"})
    (lint,) = [m for m in first["messages"] if m["source"] == "validation"]
    assert "species `C` starts at 0 and stays 0" in lint["message"]
    widen = {"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e2}
    refit = _call(mcp, "make_changes", {"parameters": [widen], "justification": "widen k1"})
    assert refit["committed"] is True, refit
    assert refit["messages"] == [
        {
            "level": "warning",
            "source": "validation",
            "message": "1 warning(s) unchanged since version 0, naming `C`, `r3`.",
        }
    ]
    assert _call(mcp, "get_version", {"version": 1})["edit_warnings"] == [lint]
    assert _call(mcp, "get_version", {"version": 0})["edit_warnings"] == first["messages"]
    # Kept out of `list_versions`, whose rows every turn may re-read.
    assert all("edit_warnings" not in row for row in _listed(_call(mcp, "list_versions", {})))


def _text(mcp, name, args):
    """A tool's text return (FastMCP wraps a str in {"result": ...})."""
    return _listed(_call(mcp, name, args))


def test_a_scheme_mechanism_builds_and_is_listed_as_written(tmp_path):
    """A mechanism written as its own PySB rules joins the run's library: rows use it, the model
    shows it as written, and `list_mechanisms` lists it beside the library's own entries."""
    mcp = _statements_server(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "A becomes B by a rule of my own",
            "statements": [_statement_row()],
            "bindings": {"conv": "hop"},
            "mechanisms": [
                {"statement_type": "PopulationTransition", "policy": "hop",
                 "scheme": "source() >> target() @ k_hop", "parameters": ["k_hop"]}
            ],
        },
    )
    assert out["applied"] is True, out
    (stored,) = json.loads(
        (tmp_path / "prov" / "versions" / "v0" / "statements.json").read_text()
    )["bindings"].values()
    assert stored["emission"]["parameters"] == ["conv_k_hop"]
    listed = _text(mcp, "list_mechanisms", {"statement_types": ["PopulationTransition"]})
    assert (
        "PopulationTransition | hop (written this run) | parameters: k_hop\n"
        "  source() >> target() @ k_hop"
    ) in listed
    assert "PopulationTransition | mass_action | parameters: k\n" in listed
    index = _text(mcp, "list_mechanisms", {}).splitlines()
    assert ("PopulationTransition [roles source, target]: hop(k_hop) (written this run), "
            "mass_action(k)") in index
    model = _text(mcp, "get_model", {"format": "statements"})
    assert (
        "mechanism hop: PopulationTransition, scheme, parameters k_hop\n"
        "  source() >> target() @ k_hop"
    ) in model


def test_a_scheme_naming_a_state_its_molecule_lacks_is_refused(tmp_path):
    """Refused at the call, naming the molecule's sites, rather than built into rules that never
    fire."""
    out = _call(
        _statements_server(tmp_path),
        "make_changes",
        {
            "justification": "A becomes B once primed",
            "statements": [_statement_row()],
            "bindings": {"conv": "primed"},
            "mechanisms": [
                {"statement_type": "PopulationTransition", "policy": "primed",
                 "scheme": "source(primed='yes') >> target() @ k", "parameters": ["k"]}
            ],
        },
    )
    assert out["applied"] is False
    assert "adds site 'primed' to A with the one state 'yes'" in out["error"]
    assert "A has no sites" in out["error"]


@pytest.mark.parametrize("rows, bindings, at", [
    ([], {}, 0),
    # A row in two bindings is one statement.
    (["r: RAF phosphorylates MEK at S218", "m: MEK{pS218} phosphorylates ERK at T185",
      "j: MEK{pS218} phosphorylates JNK at T183"], {"r+m": "cascade", "r+j": "cascade"}, 3),
])
def test_the_result_names_the_sites_a_scheme_added(tmp_path, rows, bindings, at):
    out = _call(
        _statements_server(tmp_path),
        "make_changes",
        {
            "justification": "A primes, then becomes B",
            "statements": [*rows, _statement_row()],
            "bindings": {**bindings, "conv": "primed"},
            "mechanisms": [*[
                {"statement_type": "Phosphorylation+Phosphorylation", "policy": "cascade",
                 "scheme": "sub_1(mod_1='off') >> sub_1(mod_1='on') @ k*amount(enz_0)",
                 "parameters": ["k"]}] * bool(rows),
                {"statement_type": "PopulationTransition", "policy": "primed",
                 "scheme": "source(phase='naive') >> source(phase='primed') @ kp\n"
                           "source(phase='primed') >> target() @ k",
                 "parameters": ["kp", "k"]}
            ],
        },
    )
    assert out["applied"] is True, out
    assert any(
        "schemes added sites no row or entity gives: A phase ['naive', 'primed'] "
        f"(`statements[{at}]`)"
        in m["message"]
        for m in out["messages"]
    )


def test_list_mechanisms_exists_only_with_the_route(tmp_path):
    names = lambda mcp: {t.name for t in asyncio.run(mcp.list_tools())}  # noqa: E731
    assert "list_mechanisms" not in names(_server(tmp_path / "plain"))
    assert "list_mechanisms" in names(_statements_server(tmp_path))


def test_list_mechanisms_shows_two_step_as_its_rules(tmp_path):
    listed = _text(
        _statements_server(tmp_path), "list_mechanisms", {"statement_types": ["Phosphorylation"]}
    )
    assert (
        "Phosphorylation | indra_two_step | parameters: kc, kf, kr\n"
        "  enz(sub=None) + sub(mod='off', enz=None) >> enz(sub=1) % sub(mod='off', enz=1) @ kf"
    ) in listed


def test_list_mechanisms_without_types_is_an_index_of_their_parameters(tmp_path):
    """#191: every mechanism's rules at once was 7-9k tokens of a lead's context for the whole
    run. The index names each entry with its parameters, the types sharing their entries on one
    line, and the rules come from the types asked for, several in one call."""
    mcp = _statements_server(tmp_path)
    index = _text(mcp, "list_mechanisms", {})
    assert " >> " not in index
    (line,) = [line for line in index.splitlines() if "Phosphorylation" in line.split(": ")[0]]
    assert line.startswith("Acetylation, ") and "indra_two_step(kc, kf, kr)" in line
    assert "[roles enz, sub]: " in line
    assert "Dephosphorylation" not in line.split(": ")[0]
    both = _text(mcp, "list_mechanisms", {"statement_types": ["Complex", "Conversion"]})
    assert "Complex | indra_default | parameters: kf, kr" in both
    assert "Conversion | mass_action | parameters: k" in both
    assert _text(mcp, "list_mechanisms", {"statement_types": ["Complex", "Nope"]}).startswith(
        "no mechanism for Nope; the statement types are"
    )


def test_a_written_mechanism_the_placeholder_cannot_build_stays_listed():
    """A scheme reading a partner only its row's statement names (`amount(PTEN)`) fails on the
    placeholder statement; the index lists it by what it declares and its type's rules show it as
    written (review of #198). ActiveForm's built-ins, which build no rule, stay out."""
    from types import SimpleNamespace

    from petab_mcp.server import _mechanisms_text

    scheme = "enz() + sub(mod='off') >> enz() + sub(mod='on') @ kf/(1 + amount(PTEN)/Ki)"
    session = SimpleNamespace(mechanisms={("Phosphorylation", "pten"): {
        "statement_type": "Phosphorylation", "policy": "pten", "scheme": scheme,
        "parameters": ["kf", "Ki"]}})
    index = _mechanisms_text(session, None).splitlines()
    assert "Phosphorylation [roles enz, sub]: basal(k), indra_default(kf), indra_interactions_only(kf), " \
        "indra_michaelis_menten(Km, kc), indra_two_step(kc, kf, kr), processive(kf), " \
        "pten(Ki, kf) (written this run)" in index
    assert not any(line.startswith("ActiveForm") for line in index)
    assert (
        f"Phosphorylation | pten (written this run) | parameters: Ki, kf\n  {scheme}"
    ) in _mechanisms_text(session, ["Phosphorylation"])


def test_a_library_gap_is_its_own_rejection(tmp_path):
    """A pair the library does not hold must stay countable apart from a malformed call — it is
    the to-do list for the library. INDRA's default asked of a type INDRA does not have is one."""
    out = _call(
        _statements_server(tmp_path),
        "make_changes",
        {"justification": "x", "statements": [_statement_row()],
         "bindings": {"conv": "indra_default"}},
    )
    assert out["applied"] is False and out["error_cause"] == "library_gap"


def test_a_malformed_mechanism_is_not_counted_as_a_library_gap(tmp_path):
    """Every MechanismError counted as a gap, so the library's to-do list was mostly typos."""
    bad = {**_SATURATING, "scheme": "source() >> target() @ vmax / (K + nowhere)"}
    out = _call(
        _statements_server(tmp_path),
        "make_changes",
        {"justification": "x", "statements": [_statement_row()],
         "bindings": {"conv": "saturating"}, "mechanisms": [bad]},
    )
    assert out["applied"] is False and out["error_cause"] == "malformed_mechanism"


def test_an_unreadable_statement_is_refused_not_dropped(tmp_path):
    """INDRA's reader drops what it cannot parse with only a logged warning; a silently shorter
    model would then be fitted and committed."""
    row = _statement_row(type_="NotAStatement")
    out = _call(
        _statements_server(tmp_path),
        "make_changes",
        {"justification": "x", "statements": [row], "bindings": {"conv": "mass_action"}},
    )
    assert out["applied"] is False and out["error_cause"] == "unreadable_statement"


def test_a_statement_missing_a_field_is_refused_by_name(tmp_path):
    """A mod without `mod_type` escaped make_changes as a raw AttributeError; it is refused, the
    row and the field named, before INDRA reads anything."""
    row = {
        "statement": {"type": "Phosphorylation", "enz": {"name": "A"}, "sub": {"name": "B", "mods": [{}]}},
        "prefix": "p",
    }
    out = _call(
        _statements_server(tmp_path),
        "make_changes",
        {"justification": "x", "statements": [row], "bindings": {"p": "default"}},
    )
    assert out["applied"] is False and out["error_cause"] == "unreadable_statement"
    assert "`p`: `sub.mods[0]` has no `mod_type`, one of [" in out["error"]


def test_a_translocation_to_and_from_nowhere_is_refused_as_written(tmp_path):
    """`A moves`, every field present, was refused only once it built no rule, and told to give
    the row a policy that builds one; INDRA's own check of a statement refuses it first."""
    out = _call(
        _statements_server(tmp_path),
        "make_changes",
        {"justification": "x", "statements": ["conv: A becomes B", "t: A moves"],
         "bindings": {"conv": "mass_action", "t": "default"}},
    )
    assert out["applied"] is False and out["error_cause"] == "unreadable_statement"
    assert "`t`: Translocation with no locations. NOTHING was applied." in out["error"]


def test_a_move_writing_its_molecule_elsewhere_than_from_is_refused(tmp_path):
    """Round thirty-three: `A{@nucleus} moves to mitochondria` built a rule moving cytoplasmic A,
    a move reading only `from`."""
    out = _call(_statements_server(tmp_path), "make_changes", {
        "justification": "x",
        "statements": ["conv: A becomes B", "t: A{@nucleus} moves to mitochondria"],
        "bindings": {"conv": "mass_action", "t": "default"}})
    assert out["applied"] is False
    assert ("`t` writes A in the nucleus on the molecule it moves, where a move reads only `from`: "
            "write `A moves from nucleus to mitochondria`") in out["error"]


def test_a_move_to_where_its_molecule_is_written_is_refused(tmp_path):
    """Round thirty-four: `A{@nucleus} moves to nucleus` was told to write `A moves from nucleus to
    nucleus`, which changes nothing."""
    out = _call(_statements_server(tmp_path), "make_changes", {
        "justification": "x",
        "statements": ["conv: A becomes B", "t: A{@nucleus} moves to nucleus"],
        "bindings": {"conv": "mass_action", "t": "default"}})
    assert out["applied"] is False
    assert ("`t` moves A to the nucleus, where it writes it already: a move from a place to itself "
            "changes nothing") in out["error"]


def test_a_type_the_library_lacks_is_a_library_gap(tmp_path):
    """INDRA's own types are statement types whether or not the library has a mechanism for them:
    refused as no statement type, RegulateAmount was neither counted as a gap nor pointed at
    `mechanisms`."""
    row = {
        "statement": {"type": "RegulateAmount", "subj": {"name": "A"}, "obj": {"name": "B"}},
        "prefix": "h",
    }
    out = _call(
        _statements_server(tmp_path),
        "make_changes",
        {"justification": "x", "statements": [row], "bindings": {"h": {"policy": "indra_default"}}},
    )
    assert out["applied"] is False and out["error_cause"] == "library_gap", out


def test_a_crash_building_statements_is_logged_and_raised(tmp_path, monkeypatch):
    """Only refusals were caught there, so a crash building the model escaped make_changes with
    nothing in errors.jsonl, the run's record of crashes; it is still raised, not refused."""

    def crash(*args, **kwargs):
        raise RuntimeError("UNIQUE_CRASH")

    monkeypatch.setattr(O, "statements_to_antimony", crash)
    with pytest.raises(Exception, match="UNIQUE_CRASH"):
        _call(
            _statements_server(tmp_path),
            "make_changes",
            {"justification": "x", "statements": [_statement_row()],
             "bindings": {"conv": "mass_action"}},
        )
    assert "UNIQUE_CRASH" in (tmp_path / "prov" / "errors.jsonl").read_text()


def test_an_activation_without_obj_activity_builds(tmp_path):
    """The default the statement type documents is filled before INDRA reads the row, and stored
    with it, so the model builds and the row renders as it was read."""
    row = {
        "statement": {"type": "Activation", "subj": {"name": "A"}, "obj": {"name": "B"}},
        "prefix": "act",
    }
    out = _call(
        _statements_server(tmp_path),
        "make_changes",
        {"justification": "x", "statements": [row], "bindings": {"act": "default"}},
    )
    assert out["applied"] is True, out
    (stored,) = json.loads(
        (tmp_path / "prov" / "versions" / "v0" / "statements.json").read_text()
    )["rows"]
    assert stored["statement"]["obj_activity"] == "activity"


def test_a_repeated_prefix_is_refused_before_assembly(tmp_path):
    """Two rows minting the same parameter names clash inside PySB, whose error is not one the
    tool boundary catches."""
    rows = [_statement_row(), _statement_row()]
    out = _call(
        _statements_server(tmp_path),
        "make_changes",
        {"justification": "x", "statements": rows, "bindings": {"conv": "mass_action"}},
    )
    assert out["applied"] is False and out["error_cause"] == "duplicate_prefix"


def test_a_misspelt_policy_is_not_counted_as_a_library_gap(tmp_path):
    """Every pair the library lacked was a gap, so a typo (`mass_actoin`) joined the library's
    to-do list. It is malformed, and the refusal names the policy meant."""
    out = _call(
        _statements_server(tmp_path),
        "make_changes",
        {"justification": "x", "statements": [_statement_row()],
         "bindings": {"conv": "mass_actoin"}},
    )
    assert out["applied"] is False and out["error_cause"] == "malformed_mechanism"
    assert "(did you mean 'mass_action'?)" in out["error"]


def test_statement_species_take_the_problems_own_initial_conditions(tmp_path):
    """The first version minted a fixed one-unit initial amount per species, so every population
    started at one unit and the initial amounts the problem ships went unused. The toy ships
    `A_init` and `B_init` fixed; both must survive, and no other IC row may appear."""
    mcp = _statements_server(tmp_path)
    _call(mcp, "make_changes", {"justification": "A becomes B", "statements": [_statement_row()],
                                "bindings": {"conv": "mass_action"}})
    ids = {r["parameterId"] for r in _call(mcp, "get_parameters", {})["result"]}
    assert {"A_init", "B_init"} <= ids
    assert not {i for i in ids if i.endswith("_0")}


def test_a_binding_to_a_seed_or_a_species_is_refused_saying_what_reads_it(tmp_path):
    """A binding to a shipped seed, `k="A_init"`, met PySB's duplicate name once the seed made
    `A_init` again, and one to a readout id, `k="Btot"`, libSBML's duplicate id beside the
    readout: both escaped make_changes raw."""
    mcp = _statements_server(tmp_path, extra=', "Btot": {"name": "B"}')
    for binding, ident, what, instead in (
        ("A_init", "A_init", "a starting amount", "which only `seeds` declares"),
        ("Btot", "Btot", "a species", "`Btot` is the amount of the agent the entity map"),
        ("k1*Btot", "Btot", "a species", "by that agent's own name and sites"),
    ):
        out = _call(mcp, "make_changes", {
            "justification": "x", "statements": [_statement_row()],
            "bindings": {"conv": {"policy": "mass_action", "parameters": {"k": binding}}}})
        assert out["error_cause"] == "malformed_mechanism", out
        assert f"row 'conv' binds 'conv_k' over '{ident}', which names {what}," in out["error"]
        assert instead in out["error"]


def test_a_binding_to_a_shipped_parameter_reads_its_row(tmp_path):
    """How a problem id enters a rate: the row's `k` becomes the toy's own `k1`, which keeps its
    row, and nothing is minted beside it."""
    mcp = _statements_server(tmp_path)
    out = _call(mcp, "make_changes", {"justification": "x", "statements": [_statement_row()],
                                      "bindings": {"conv": "mass_action k=k1"}})
    assert out["applied"] is True, out
    rows = {r["parameterId"]: r for r in _call(mcp, "get_parameters", {})["result"]}
    assert "conv_k" not in rows and rows["k1"]["nominalValue"] == 0.5


_SATURATING = {
    "statement_type": "PopulationTransition",
    "policy": "saturating",
    "scheme": "source() >> target() @ vmax / (K + amount(source))",
    "parameters": ["vmax", "K"],
}


def test_the_statements_view_names_an_input_of_a_chain_by_its_form(tmp_path):
    """review of round thirty-one R5: `D{pS5}` and `D`, two inputs of one rate, were shown as one
    molecule claimed both ways."""
    mcp = _statements_server(tmp_path)
    assert _call(mcp, "make_changes", {
        "justification": "two forms of D",
        "statements": ["conv: A -> B", "x: D{pS5} inhibits K", "y: D activates K",
                       "p: K phosphorylates S at S1", "q: Q phosphorylates D at S5"],
        "bindings": {"conv": "mass_action", "x+y+p": "fold", "q": "indra_default"},
        "mechanisms": [{"statement_type": "Inhibition+Activation+Phosphorylation",
                        "policy": "fold", "parameters": ["k"],
                        "scheme": "sub(mod_2='off') >> sub(mod_2='on') @ "
                                  "k*amount(subj_1)/(1 + amount(subj_0))"}]})["applied"] is True
    # A D{pS5} is a D too, which the rate reads: each is signed given the other.
    assert ("binding x+y+p: fold; inhibited by D{pS5} (modulated, from its rate), "
            "activated by D (modulated, from its rate)\n"
            in _text(mcp, "get_model", {"format": "statements"}))


def test_a_mechanism_the_agent_writes_stays_in_the_run_library(tmp_path):
    """The library is not closed: an entry written in one call serves every later call without
    being resent, and the version that used it records its definition."""
    mcp = _statements_server(tmp_path)
    row = _statement_row()
    args = {"justification": "saturating", "statements": [row],
            "bindings": {"conv": "saturating"}, "mechanisms": [_SATURATING]}
    assert _call(mcp, "make_changes", args)["committed"] is True
    (stored,) = json.loads(
        (tmp_path / "prov" / "versions" / "v0" / "statements.json").read_text()
    )["bindings"].values()
    assert stored["mechanism"]["scheme"] == _SATURATING["scheme"]
    model = _text(mcp, "get_model", {"format": "statements"})
    assert ("scheme, parameters vmax, K\n"
            "  source() >> target() @ vmax / (K + amount(source))") in model
    row["prefix"] = "conv2"  # a different structure, so the de-dup does not refuse the refit
    again = _call(mcp, "make_changes", {"justification": "reuse", "statements": [row],
                                        "bindings": {"conv2": "saturating"}})
    assert again["applied"] is True


def test_a_written_mechanism_no_row_uses_survives_a_resume(tmp_path):
    """The run keeps a mechanism it wrote whether or not a row uses it. A resume read them back
    off the rows alone, so one no row used was in the library live and gone after a resume."""
    mcp = _statements_server(tmp_path)
    args = {"justification": "x", "statements": [_statement_row()],
            "bindings": {"conv": "mass_action"}, "mechanisms": [_SATURATING]}
    assert _call(mcp, "make_changes", args)["committed"] is True
    row = {**_statement_row(), "prefix": "conv2"}
    resumed = _statements_server(tmp_path)
    out = _call(resumed, "make_changes", {"justification": "y", "statements": [row],
                                          "bindings": {"conv2": "saturating"}})
    assert out["applied"] is True, out.get("error")


def test_a_kind_made_from_nothing_is_said_to_start_empty(tmp_path):
    """A kind made by zero-order synthesis started at 0 and the result said nothing."""
    rows = [_statement_row(), "syn: B is produced"]
    out = _call(_statements_server(tmp_path), "make_changes", {
        "justification": "x", "statements": rows,
        "bindings": {"conv": "mass_action", "syn": "default"}})
    assert out["applied"] is True, out
    assert any("from nothing" in m["message"] and ": B." in m["message"] for m in out["messages"])


def test_a_written_mechanism_is_not_redefined_in_place(tmp_path):
    """Earlier versions were built with the first definition; changing it under the same name
    would change what their records mean."""
    mcp = _statements_server(tmp_path)
    rows = {"statements": [_statement_row()], "bindings": {"conv": "saturating"}}
    _call(
        mcp,
        "make_changes",
        {"justification": "x", **rows, "mechanisms": [_SATURATING]},
    )
    changed = {**_SATURATING, "scheme": "source() >> target() @ vmax*K"}
    out = _call(
        mcp, "make_changes", {"justification": "y", **rows, "mechanisms": [changed]}
    )
    assert out["applied"] is False and out["error_cause"] == "mechanism_redefined"


def test_a_version_without_new_rows_keeps_its_parents(tmp_path):
    """A bounds-only commit keeps the model its rows built, so it keeps the rows and the
    mechanisms they name. It stored none, so restoring it restored none: the model no longer read
    as built from statements, and a row naming the written mechanism was refused."""
    mcp = _statements_server(tmp_path)
    row = _statement_row()
    args = {"justification": "saturating", "statements": [row],
            "bindings": {"conv": "saturating"}, "mechanisms": [_SATURATING]}
    assert _call(mcp, "make_changes", args)["committed"] is True
    widen = [{"parameter_id": "conv_vmax", "lower_bound": 1e-3, "upper_bound": 100.0}]
    out = _call(mcp, "make_changes", {"justification": "widen", "parameters": widen})
    assert out["committed"] is True
    versions = tmp_path / "prov" / "versions"
    stored = (versions / "v0" / "statements.json").read_text()
    assert (versions / "v1" / "statements.json").read_text() == stored
    # A durable resume restores HEAD, v1: its rows, and the mechanism they were written with.
    resumed = _statements_server(tmp_path)
    model = _call(resumed, "get_model", {"format": "statements"})["result"]
    assert "mechanism saturating" in model
    row["prefix"] = "conv2"
    reuse = {"justification": "reuse", "statements": [row], "bindings": {"conv2": "saturating"}}
    assert confirmed(lambda: _call(resumed, "make_changes", reuse))["applied"] is True
    # Model text without rows changes the model under them: that version records none. A server
    # offers the text routes or `statements`, never both, so the text comes from a server without
    # the map resuming the same store.
    text = _server(tmp_path)
    by_hand = {"justification": "by hand", "antimony": _antimony()}
    out = confirmed(lambda: _call(text, "make_changes", by_hand))
    assert out["committed"] is True
    assert not (versions / "v3" / "statements.json").exists()
    # Resumed at v3, which has no rows, the run's written mechanisms still come back: a row names
    # one, and it may not be redefined.
    again = _statements_server(tmp_path)
    row["prefix"] = "conv3"
    rows = {"statements": [row], "bindings": {"conv3": "saturating"}}
    back = {"justification": "back", **rows}
    assert confirmed(lambda: _call(again, "make_changes", back))["applied"] is True
    changed = {**_SATURATING, "scheme": "source() >> target() @ vmax*K"}
    redefined = {"justification": "y", **rows, "mechanisms": [changed]}
    out = confirmed(lambda: _call(again, "make_changes", redefined))
    assert out["error_cause"] == "mechanism_redefined"


def test_a_declared_unit_seed_is_fixed_not_estimated(tmp_path):
    """`seeds`: a population declared to start at 1 takes reconcile's unit
    normalisation, fixed, where the default seed would have estimated an `A_init`: one parameter
    too many."""
    mcp = _statements_server(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "A becomes B",
            "statements": [_statement_row()],
            "bindings": {"conv": "mass_action"},
            "seeds": [{"agent": {"name": "A"}, "amount": 1, "name": "A_start"}],
        },
    )
    assert out["applied"] is True
    rows = {r["parameterId"]: r for r in _call(mcp, "get_parameters", {})["result"]}
    assert "A_start_init" in rows
    # The toy also SHIPS a fixed `A_init` row, which stays; neither may cost a k.
    assert not any(int(rows[p]["estimate"]) for p in ("A_start_init", "A_init") if p in rows)
    stored = json.loads((tmp_path / "prov" / "versions" / "v0" / "statements.json").read_text())
    assert stored["seeds"] == [{"name": "A_start", "agent": {"name": "A"}, "amount": 1}]


def test_a_redeclared_seed_moves_its_row(tmp_path):
    """A seed declared at 1 stayed FIXED at 1 through every later declaration."""
    mcp = _statements_server(tmp_path)
    rows = []
    for amount in (1, 5, 1):
        seed = {"agent": {"name": "A"}, "amount": amount, "name": "A_start"}
        args = {"justification": "A starts", "statements": [_statement_row()],
                "bindings": {"conv": "mass_action"}, "seeds": [seed]}
        assert _call(mcp, "make_changes", args)["applied"] is True
        params = {r["parameterId"]: r for r in _call(mcp, "get_parameters", {})["result"]}
        row = params["A_start_init"]
        rows.append((row["nominalValue"], int(row["estimate"])))
        structure = _call(mcp, "get_model_structure", {"initial_conditions": ""})
        view = {r["species"]: r for r in structure["initial_conditions"]}["A"]
        assert (view["ic_parameter"], view["t0"]) == ("A_start_init", row["nominalValue"])
    assert rows == [(1.0, 0), (5.0, 1), (1.0, 0)]


def _seeds_call(mcp, seeds):
    return _call(mcp, "make_changes", {
        "justification": "A starts in two forms", "statements": [_statement_row()],
        "bindings": {"conv": "mass_action"}, "seeds": seeds})


def test_a_wild_type_and_its_mutant_seed_each_under_its_forms_name(tmp_path):
    """Two seeds of one agent without `name` both took the agent's, and the build refused them as
    named twice without saying what to send (PEtab-MCP#165: `BRAF` beside
    `BRAF{mut:V600E}`, in three of five runs)."""
    mcp = _statements_server(tmp_path)
    out = _seeds_call(mcp, [{"agent": "A", "amount": "1 - mutant_A"},
                            {"agent": "A{mut:V600E}", "amount": "mutant_A"}])
    assert out["applied"] is True, out.get("error")
    assert [s["name"] for s in _stored_rows(tmp_path, 0)["seeds"]] == ["A", "A_V600E"]
    shown = _text(mcp, "get_model", {"format": "statements"})
    assert "seed A: A = 1 - mutant_A\nseed A_V600E: A{mut:V600E} = mutant_A" in shown


def test_set_seed_of_a_second_form_joins_the_first(tmp_path):
    """A `set_seed` without `name` replaced the seed of the agent's name: a pre-phosphorylated
    pool replaced the unmodified one it was to join (PEtab-MCP#165)."""
    mcp = _statements_server(tmp_path)
    assert _seeds_call(mcp, [{"agent": "A", "amount": 1}])["applied"] is True
    out = _call(mcp, "make_changes", {
        "justification": "part of A starts phosphorylated",
        "statement_edits": [{"op": "set_seed", "agent": "A{pY10}", "amount": 0.5}]})
    assert out["applied"] is True, out.get("error")
    assert out["statement_edits_applied"] == ["set_seed A_pY10"]
    assert [s["name"] for s in _stored_rows(tmp_path, 1)["seeds"]] == ["A", "A_pY10"]
    assert "A_pY10_init" in {r["parameterId"] for r in _call(mcp, "get_parameters", {})["result"]}


def test_two_seeds_of_one_form_are_refused_as_one_species_seeded_twice(tmp_path):
    """Only two seeds of one form share a default name, and renaming one would not help."""
    out = _seeds_call(_statements_server(tmp_path), [{"agent": "A{pY10}", "amount": 1},
                                                     {"agent": "A{pY10}", "amount": 2}])
    assert out["error_cause"] == "duplicate_seed"
    assert "`seeds[0]` and `seeds[1]` both seed `A{pY10}`" in out["error"]


def test_a_shared_name_is_refused_with_the_second_seed_named_apart(tmp_path):
    """The refusal said a second seed needs a name of its own, but not which, nor how to send it
    (PEtab-MCP#165); it now gives the second entry back, named."""
    out = _seeds_call(_statements_server(tmp_path), [
        {"agent": "A", "amount": "1 - mutant_A"},
        {"name": "A", "agent": "A{mut:V600E}", "amount": "mutant_A"}])
    assert out["error_cause"] == "duplicate_seed"
    assert ('`seeds[1]` is named `A`, as `seeds[0]` is (a seed without `name` is named after '
            'its agent and form); each seed is `<name>_init`, so name the second apart: '
            '`{"name": "A_V600E", "agent": "A{mut:V600E}", "amount": "mutant_A"}`') in out["error"]


def test_a_held_input_is_reported_at_its_condition_value(tmp_path, add_condition):
    """The view reported a held input as starting empty, though the condition table held it at
    its dose."""
    shutil.copytree(YAML_PATH.parent, tmp_path / "problem")
    add_condition(tmp_path / "problem" / "problem.yaml", "E_0", 3.0)
    (tmp_path / "problem" / "inputs.tsv").write_text(
        "inputId\tformula\tconditionInputs\nE\tpiecewise(E_0, time <= 10, 0)\tE_0\n"
    )
    mcp = _statements_server(tmp_path, yaml_path=tmp_path / "problem" / "problem.yaml")
    feed = {**_statement_row(), "prefix": "feed"}
    feed["statement"] = {**feed["statement"], "source": {"name": "E"}}
    out = _call(
        mcp,
        "make_changes",
        {"justification": "E feeds B", "statements": [_statement_row(), feed],
         "bindings": {"conv": "mass_action", "feed": "mass_action"}},
    )
    assert out["applied"] is True, out
    ics = {r["species"]: r for r in _call(mcp, "get_model_structure", {"initial_conditions": ""})["initial_conditions"]}
    assert (ics["E"]["t0_source"], ics["E"]["t0"]) == ("rule", 3.0)


def test_an_empty_entity_map_still_offers_the_route(tmp_path):
    """Starts travel with the statements, so a problem may need nothing from its map; withheld on
    an EMPTY map, the route did not exist and every statements call was refused."""
    entity_map = tmp_path / "entities.json"
    entity_map.write_text("{}")
    mcp = create_server(
        str(YAML_PATH),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
        auto_fit=False,
        entity_map=str(entity_map),
    )
    assert "statements" in _make_changes_schema(mcp)


def _problem_ids_server(tmp_path, add_condition, *, fixed_d=False, dose=False):
    """The toy with a shipped FIXED `d`, or a dose column `EGF_0` that an input's ramp reads."""
    work = tmp_path / "problem"
    shutil.copytree(YAML_PATH.parent, work)
    if fixed_d:
        with (work / "parameters.tsv").open("a") as fh:
            fh.write("d\tlog10\t1e-12\t1000.0\t1.0\tfalse\n")
    if dose:
        add_condition(work / "problem.yaml", "EGF_0", 1.0)
        (work / "inputs.tsv").write_text(
            "inputId\tformula\tconditionInputs\nEGF\tpiecewise(EGF_0, time <= 10, 0)\tEGF_0\n"
        )
    return _statements_server(tmp_path, yaml_path=work / "problem.yaml")


def _hop(mcp, rate, parameters=("k",), binding=None):
    """`A becomes B` at ``rate``, its row bound by ``binding``."""
    definition = {"statement_type": "PopulationTransition", "policy": "hop",
                  "parameters": list(parameters), "scheme": f"source() >> target() @ {rate}"}
    bound = {"policy": "hop"} | ({"parameters": binding} if binding else {})
    return _call(mcp, "make_changes", {"justification": "A becomes B",
                                       "statements": [_statement_row()],
                                       "bindings": {"conv": bound}, "mechanisms": [definition]})


def test_a_shipped_fixed_parameter_enters_a_written_rate_through_the_binding(
    tmp_path, add_condition
):
    """`d` in a scheme's rate, meaning the shipped FIXED `d`, became a new estimated `conv_d` in
    its place."""
    mcp = _problem_ids_server(tmp_path, add_condition, fixed_d=True)
    out = _hop(mcp, "k*d")
    assert out["applied"] is False
    assert "`d` is a parameter the problem ships" in out["error"]
    assert "enters through a row's binding" in out["error"]
    out = _hop(mcp, "k*kd", ("k", "kd"), {"kd": "d"})
    assert out["applied"] is True, out.get("error")
    rows = {r["parameterId"]: r for r in _call(mcp, "get_parameters", {})["result"]}
    assert not int(rows["d"]["estimate"]) and "conv_kd" not in rows and "conv_d" not in rows


def test_a_condition_input_enters_a_written_rate_through_the_binding(
    tmp_path, add_condition
):
    """A dose column, `EGF_0`, in a scheme's rate became a constant `conv_EGF_0` the condition
    table never set."""
    mcp = _problem_ids_server(tmp_path, add_condition, dose=True)
    out = _hop(mcp, "k*EGF_0")
    assert out["applied"] is False
    assert "`EGF_0` is a condition input" in out["error"]
    out = _hop(mcp, "k*dose", ("k", "dose"), {"dose": "EGF_0"})
    assert out["applied"] is True, out.get("error")
    rows = {r["parameterId"] for r in _call(mcp, "get_parameters", {})["result"]}
    assert "EGF_0" not in rows and "conv_dose" not in rows  # the condition table sets it


def _input_server(tmp_path, add_condition):
    """The toy with a condition input `EGF` the entity map does not map, as in every gemot run."""
    work = tmp_path / "problem"
    shutil.copytree(YAML_PATH.parent, work)
    add_condition(work / "problem.yaml", "EGF", 1.0)
    return _statements_server(tmp_path, yaml_path=work / "problem.yaml")


def test_a_condition_input_stated_as_an_agent_is_told_to_move_to_the_binding(
    tmp_path, add_condition
):
    """`EGF` stated in a row and read in a binding was refused as "a molecule", and dropping it
    from both failed as an unread target: 4-7 calls each in the three raimundez runs (#193)."""
    feed = {**_statement_row(), "prefix": "feed"}
    feed["statement"] = {**feed["statement"], "source": {"name": "EGF"}}
    out = _call(_input_server(tmp_path, add_condition), "make_changes", {
        "justification": "EGF drives A to B",
        "statements": [_statement_row(), feed],
        "bindings": {"conv": {"policy": "mass_action", "parameters": {"k": "k0*EGF"}},
                     "feed": "mass_action"}})
    assert out["applied"] is False
    assert 'drop it from the statement and read it in the binding, `k="k*EGF"`' in out["error"]


def test_a_condition_input_no_row_reads_blocks_nothing(tmp_path, add_condition):
    """`EGF`, read by no row, was refused as an invalid target, ahead of an unknown bound (#193).
    The reconcile declares it now (PEtab-MCP#332), so the bound is the one error."""
    out = _call(_input_server(tmp_path, add_condition), "make_changes", {
        "justification": "A becomes B", "statements": [_statement_row()],
        "bindings": {"conv": "mass_action"},
        "parameters": [{"parameter_id": "nope", "lower_bound": 1e-3, "upper_bound": 1e3}]})
    assert out["applied"] is False
    assert "Unknown parameter id 'nope'" in out["error"] and "invalid targets" not in out["error"]


def _serum_call(mcp, amount, rows=()):
    return _call(mcp, "make_changes", {
        "justification": "serum is present", "statements": [_statement_row(), *rows],
        "bindings": {"conv": "mass_action", **{r["prefix"]: "mass_action" for r in rows}},
        "seeds": [{"agent": "Serum", "amount": amount}]})


@pytest.mark.parametrize(("amount", "pruned"), [("2*EGF", True), ("EGF", False)])
def test_a_seed_nothing_reads_names_the_input_it_leaves_unread(
    tmp_path, add_condition, amount, pruned
):
    """raimundez's `Serum`, seeded at `full_medium` and read by no row, was pruned with the
    input's only reader in 27 of 33 edits, and no reply said so (PEtab-MCP#205). At the id alone
    the seed makes `Serum` that input (#199): kept, but read by nothing all the same."""
    out = _serum_call(_input_server(tmp_path, add_condition), amount)
    assert out["applied"] is True, out.get("error")
    said = [m["message"] for m in out["messages"]]
    removed = [m for m in said if m.startswith("Removed species")]
    assert bool(removed) == pruned
    assert all(re.fullmatch(r"Removed species nothing in the model reads, with their initial "
                            r"amounts: `Serum\(\)` \(`__s\d+`\)\.", m) for m in removed)
    assert any(m.startswith("condition target(s) `EGF` are read by nothing in the model, or only "
                            "by assignment rules nothing reads, so the model never sees their "
                            "value.") for m in said)


def test_a_seed_at_an_input_a_row_reads_is_neither_removed_nor_unread(tmp_path, add_condition):
    """The #199 route the warnings point to: no warning of either kind."""
    feed = {**_statement_row(), "prefix": "feed"}
    feed["statement"] = {**feed["statement"], "source": {"name": "Serum"}}
    out = _serum_call(_input_server(tmp_path, add_condition), "EGF", [feed])
    assert out["applied"] is True, out.get("error")
    assert not [m for m in out["messages"] if "Removed species" in m["message"]
                or "read by nothing" in m["message"]]


def test_an_amount_edit_carrying_an_amount_is_told_where_a_seed_goes(tmp_path):
    """`statement_edits.0.amount Extra inputs are not permitted`, pydantic's own, in nearly every
    run of gemot round 3 (#193): it named neither `seeds` nor what `set_amount` is."""
    mcp = _statements_server(tmp_path)
    assert _seeds_call(mcp, [{"agent": "A", "amount": 1}])["applied"] is True
    edit = {"op": "set_amount", "name": "A", "agent": "A", "amount": 5}
    out = _call(mcp, "make_changes", {"justification": "more A", "statement_edits": [edit]})
    assert out["applied"] is False
    assert "`{op: 'set_seed', agent, amount}`" in out["error"] and "readout amount" in out["error"]


def test_an_unknown_rate_name_is_refused_with_what_the_rate_may_name(tmp_path):
    """`clock`, meaning the simulation time, became a constant `conv_clock`."""
    out = _hop(_statements_server(tmp_path), "k*clock")
    assert out["applied"] is False
    assert "it names ['clock']" in out["error"] and "'time'" in out["error"]


def test_a_row_may_be_written_in_the_notation(tmp_path):
    """The same model, sent as one line instead of JSON, its binding apart, and read back the
    same way."""
    mcp = _statements_server(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {"justification": "A becomes B", "statements": ["conv: A becomes B"],
         "bindings": {"conv": "mass_action"}},
    )
    assert out["applied"] is True
    (stored,) = json.loads(
        (tmp_path / "prov" / "versions" / "v0" / "statements.json").read_text()
    )["rows"]
    assert stored["statement"]["type"] == "PopulationTransition"
    text = _call(mcp, "get_model", {"format": "statements"})["result"]
    assert "conv: A becomes B\nbinding conv: mass_action" in text


# -- `statement_edits`: changing a statements model by its rows ----------------------
_CONV = "conv: A becomes B"
_BACK = "back: B becomes A"
#: Both rows' bindings: each on mass action.
_MASS_ACTION = {"conv": "mass_action", "back": "mass_action"}


def _stored_rows(tmp_path, version):
    path = tmp_path / "prov" / "versions" / f"v{version}" / "statements.json"
    return json.loads(path.read_text())


def _stored_bindings(tmp_path, version):
    """Version ``version``'s bindings as they were written."""
    return {key: binding_of(b) for key, b in _stored_rows(tmp_path, version)["bindings"].items()}


def _built(tmp_path, rows, bindings):
    mcp = _statements_server(tmp_path)
    out = _call(mcp, "make_changes", {"justification": "build", "statements": rows,
                                      "bindings": bindings})
    assert out["applied"] is True
    return mcp


def test_a_row_and_its_binding_are_given_apart_and_each_needs_the_other(tmp_path):
    """The statement is the claim and its binding the maths: a row with no binding, a binding
    with no row, a row still written with its binding inline (`| mass_action`) and a JSON row
    carrying `policy` are each refused by name, the last two saying how they split."""
    mcp = _statements_server(tmp_path)

    def make(**args):
        return _call(mcp, "make_changes", {"justification": "x", **args})

    out = make(statements=[_CONV, _BACK], bindings={"conv": "mass_action"})
    assert out["error_cause"] == "unbound_row" and "rows ['back'] have no binding" in out["error"]
    out = make(statements=[_CONV], bindings={"conv": "mass_action", "gone": "mass_action"})
    assert out["error_cause"] == "unbound_binding"
    assert "`bindings` ['gone'] name no row; the rows are ['conv']" in out["error"]
    out = make(statements=["conv: A becomes B | mass_action k=k1"])
    assert out["error_cause"] == "inline_binding"
    assert ('`conv: A becomes B` with `bindings={"conv": "mass_action k=k1"}`' in out["error"])
    out = make(statements=[{**_statement_row(), "policy": "mass_action", "parameters": {"k": "k1"}}])
    assert out["error_cause"] == "inline_binding"
    assert "carries ['parameters', 'policy']" in out["error"]
    assert '`conv: A becomes B` with `bindings={"conv": "mass_action k=k1"}`' in out["error"]
    out = make(statements=[_CONV], bindings={"conv": "conv: mass_action"})
    assert out["error_cause"] == "unreadable_binding" and "`bindings.conv`" in out["error"]
    assert not (tmp_path / "prov" / "versions" / "v0").exists()


def test_a_binding_in_json_names_its_policy_as_its_text_does(tmp_path):
    """`{"policy": "default"}` was taken as written, a name no entry has, while the text `default`
    read as INDRA's `indra_default`, the name the field's own description offers."""
    mcp = _statements_server(tmp_path)
    out = _call(mcp, "make_changes", {"justification": "A phosphorylates B",
                                      "statements": ["p: A phosphorylates B"],
                                      "bindings": {"p": {"policy": "default"}}})
    assert out["applied"] is True, out.get("error")
    assert _stored_bindings(tmp_path, 0) == {"p": {"policy": "indra_default"}}


def test_an_object_sent_as_a_json_string_is_read_as_the_object(tmp_path):
    """A client that writes an object argument as a JSON string (`amounts` as '{"a": "A"}') was
    refused before the tool ran, and `bindings` travels with every `statements` call: the string
    is read as the object it holds, as a list's is."""
    from petab_mcp.server import _unwrap_objectish

    mcp = _statements_server(tmp_path)
    out = _call(mcp, "make_changes", {"justification": "A becomes B", "statements": [_CONV],
                                      "bindings": '{"conv": "mass_action"}'})
    assert out["applied"] is True, out.get("error")
    assert _unwrap_objectish(' {"a": "A{pS10}"} ') == {"a": "A{pS10}"}
    assert _unwrap_objectish("{not json}") == "{not json}"
    assert _unwrap_objectish("mass_action") == "mass_action"


def test_a_malformed_row_in_an_edit_keeps_the_notations_hint(tmp_path):
    """Read early by its edit, a row that does not read lost the hint the build adds, which spells
    the notation out."""
    mcp = _built(tmp_path, [_CONV], {"conv": "mass_action"})
    out = _call(mcp, "make_changes", {"justification": "x", "statement_edits": [
        {"op": "add_row", "row": "back: B frobnicates A", "binding": "mass_action"}]})
    assert out["error_cause"] == "unreadable_statement"
    assert "unknown verb 'frobnicates'" in out["error"] and "A row is `prefix: <statement>`" in out["error"]


def test_bindings_ride_with_statements(tmp_path):
    """`bindings` give every row's binding with `statements`; under `statement_edits` a binding
    changes by its own edit."""
    (tmp_path / "alone").mkdir()
    widen = [{"parameter_id": "k1", "lower_bound": 0.01, "upper_bound": 10.0}]
    out = _call(_statements_server(tmp_path / "alone"), "make_changes",
                {"justification": "x", "bindings": {"conv": "mass_action"}, "parameters": widen})
    assert out["applied"] is False and "`bindings`, `mechanisms`" in out["error"]
    mcp = _built(tmp_path, [_CONV], {"conv": "mass_action"})
    out = _call(mcp, "make_changes", {
        "justification": "x", "bindings": {"conv": "mass_action k=k1"},
        "statement_edits": [{"op": "replace_row", "row": _CONV}]})
    assert out["applied"] is False and "`rebind`" in out["error"]


@pytest.mark.parametrize(
    "edit, said",
    [
        ({"op": "add_row", "row": _BACK}, "a new row needs its `binding`"),
        ({"op": "add_row", "row": "back: B becomes A | mass_action"},
         '`{"op": "add_row", "row": "back: B becomes A", "binding": "mass_action"}`'),
        ({"op": "replace_row", "row": "conv: A becomes B | mass_action k=k1"},
         '`{"op": "replace_row", "row": "conv: A becomes B", "binding": "mass_action k=k1"}`'),
        ({"op": "replace_row", "row": {**_statement_row(), "policy": "mass_action"}},
         '`{"op": "replace_row", "row": "conv: A becomes B", "binding": "mass_action"}`'),
        ({"op": "rebind", "prefix": "gone", "binding": "mass_action"}, "no row 'gone'"),
        ({"op": "rebind", "prefix": "conv"}, "`binding` is the row's policy"),
        ({"op": "add_row", "row": _CONV, "binding": "mass_action"}, "`rebind` its binding"),
    ],
)
def test_an_edit_missing_or_inlining_a_binding_is_refused_by_its_edit(tmp_path, edit, said):
    """A row given with its binding inside an edit was told to use `bindings`, which is refused
    beside `statement_edits`, or `add_row`, which is refused for a row that exists: the refusal
    names the edit itself, with its own `binding`. An edit that leaves a row without a binding, or
    names a row that is not there, is refused by its index."""
    mcp = _built(tmp_path, [_CONV], {"conv": "mass_action"})
    out = _call(mcp, "make_changes", {"justification": "x", "statement_edits": [edit]})
    assert out["applied"] is False and "`statement_edits[0]`" in out["error"]
    assert said in out["error"], out["error"]


def test_no_agent_facing_text_writes_a_row_with_its_binding(tmp_path):
    """One notation: the route's description, its schema, `list_mechanisms` and the skills show a
    row as its statement alone, never `prefix: <statement> | <policy>`, which is refused."""
    import re

    inline = re.compile(r"`[A-Za-z_]\w*: [^`]*? \| [a-z_]+")
    mcp = _statements_server(tmp_path)
    text = _agent_facing_text(mcp) + _text(mcp, "list_mechanisms", {})
    assert not inline.findall(text), inline.findall(text)


def test_a_statements_record_of_another_format_is_refused_by_name(tmp_path):
    """What an earlier server recorded of a binding is not what this one reads there."""
    mcp = _built(tmp_path, [_CONV, _BACK], {"conv": "mass_action", "back": "mass_action k=conv_k"})
    path = tmp_path / "prov" / "versions" / "v0" / "statements.json"
    record = json.loads(path.read_text())
    assert record.pop("format") == STATEMENTS_FORMAT
    path.write_text(json.dumps(record))
    said = "recorded in format 1, not 2: an earlier server wrote them"
    with pytest.raises(ToolError, match=said):
        _text(mcp, "get_model", {"format": "statements", "version": 0})
    assert "A -> B" in _text(mcp, "get_model", {"version": 0})
    out = _call(mcp, "make_changes", {
        "justification": "x", "base_version": 0,
        "statement_edits": [{"op": "rebind", "prefix": "back", "binding": "mass_action"}]})
    assert out["applied"] is False and said in out["error"]
    with pytest.raises(PetabMcpError, match=said):
        _statements_server(tmp_path)


def test_statement_edits_change_the_rows_they_name_and_keep_the_rest(tmp_path):
    """An edit names a row by its prefix; the rows it does not name are rebuilt as they were,
    so a revision no longer means sending the whole model again."""
    mcp = _built(tmp_path, [_CONV, _BACK], _MASS_ACTION)
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "drop the way back, then give it its own rate again",
            "statement_edits": [
                {"op": "remove_row", "prefix": "back"},
                {"op": "add_row", "row": "back2: B becomes A", "binding": "mass_action"},
                {"op": "set_seed", "agent": "A", "amount": 1, "name": "A_start"},
            ],
        },
    )
    assert out["applied"] is True
    assert out["statement_edits_applied"] == [
        "remove_row back",
        "add_row back2",
        "set_seed A_start",
    ]
    record = _stored_rows(tmp_path, 1)
    assert [r["prefix"] for r in record["rows"]] == ["conv", "back2"]
    assert {key: binding_of(b) for key, b in record["bindings"].items()} == {
        "conv": {"policy": "mass_action"}, "back2": {"policy": "mass_action"}}
    assert [s["name"] for s in record["seeds"]] == ["A_start"]


def test_a_stored_row_that_drops_a_state_is_refused_once_its_rows_are_edited(tmp_path, monkeypatch):
    """A version stored before :func:`mechanisms._refuse_dropped` keeps its model and takes new
    bounds. An edit builds every row again, so it is refused by the row that drops a state until the
    same call binds that row anew."""
    from petab_mcp import mechanisms

    with monkeypatch.context() as before:
        before.setattr(mechanisms, "_refuse_dropped", lambda *args: None)
        mcp = _built(tmp_path, [_CONV, "c: A{@cytoplasm} binds B"],
                     {"conv": "mass_action", "c": "indra_multi_way"})
    out = _call(mcp, "make_changes", {"justification": "a wider rate", "parameters": [
        {"parameter_id": "conv_k", "upper_bound": 50.0}]})
    assert out["applied"] is True, out.get("error")
    seed = {"op": "set_seed", "agent": "A", "amount": 1}
    out = _call(mcp, "make_changes", {"justification": "a unit pool", "statement_edits": [seed]})
    assert out["applied"] is False
    assert "row 'c'" in out["error"] and "no rule that holds `A{@cytoplasm}`" in out["error"]
    out = _call(mcp, "make_changes", {"justification": "a unit pool", "statement_edits": [
        seed, {"op": "rebind", "prefix": "c", "binding": "stated"}]})
    assert out["applied"] is True, out.get("error")


def test_rebind_changes_a_rows_binding_and_leaves_its_statement(tmp_path):
    """The maths of a row changes without the claim being stated again."""
    mcp = _built(tmp_path, [_CONV, _BACK], _MASS_ACTION)
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "the way back shares the forward rate",
            "statement_edits": [{"op": "rebind", "prefix": "back", "binding": "mass_action k=conv_k"}],
        },
    )
    assert out["applied"] is True, out.get("error")
    assert out["statement_edits_applied"] == ["rebind back"]
    record = _stored_rows(tmp_path, 1)
    assert [r["prefix"] for r in record["rows"]] == ["conv", "back"]
    assert record["rows"][1]["statement"] == _stored_rows(tmp_path, 0)["rows"][1]["statement"]
    assert binding_of(record["bindings"]["back"]) == {
        "policy": "mass_action", "parameters": {"k": "conv_k"}}


#: A scheme over `conv` and `back`, joined.
_JOINED = {"statement_type": "PopulationTransition+PopulationTransition", "policy": "rev",
           "scheme": "source_1() >> target_1() @ k", "parameters": ["k"]}


#: `x+conv`'s scheme: x folded into conv's rate, C read by its role.
_SLOWED = {"statement_type": "Inhibition+Conversion", "policy": "slowed",
           "scheme": "obj_from() >> obj_to() @ k/(1 + amount(subj_0)/Ki)",
           "parameters": ["k", "Ki"]}


def test_a_joint_binding_builds_one_mechanism_over_its_rows(tmp_path):
    """`x+conv` binds both rows to one scheme: its constants named after the binding, its key
    the record's and `get_model`'s, each row still its own claim. An `unbind` or a `remove_row`
    leaving the other row unbound is refused; a row `add_row` brings in unbound is joined by
    `rebind`, and a `rebind` of one row binds it alone beside its joint binding."""
    mcp = _statements_server(tmp_path)

    def make(**args):
        return _call(mcp, "make_changes", {"justification": "x", **args})

    out = make(statements=["x: C inhibits K", "conv: A -> B by K"],
               bindings={"x+conv": "slowed Ki=K_i"}, mechanisms=[_SLOWED])
    assert out["applied"] is True, out.get("error")
    record = _stored_rows(tmp_path, 0)
    assert _stored_bindings(tmp_path, 0) == {
        "x+conv": {"policy": "slowed", "parameters": {"Ki": "K_i"}}}
    assert set(record["bindings"]["x+conv"]["emission"]["parameters"]) == {"x_conv_k", "K_i"}
    assert "binding x+conv: slowed Ki=K_i" in _text(mcp, "get_model", {"format": "statements"})

    for edit in ({"op": "unbind", "prefix": "x+conv"}, {"op": "remove_row", "prefix": "conv"}):
        out = make(statement_edits=[edit])
        assert out["error_cause"] == "unbound_row", out
        assert "it takes binding `x+conv` away, which leaves `x` unbound" in out["error"]
    out = make(statement_edits=[{"op": "remove_row", "prefix": "x"},
                                {"op": "add_row", "row": "y: C inhibits K"},
                                {"op": "rebind", "prefix": "y+conv", "binding": "slowed"}])
    assert out["applied"] is True, out.get("error")
    assert _stored_bindings(tmp_path, 1) == {"y+conv": {"policy": "slowed"}}
    out = make(statement_edits=[{"op": "rebind", "prefix": "conv", "binding": "mass_action"}])
    assert out["applied"] is True, out.get("error")
    record = _stored_rows(tmp_path, 2)
    assert set(record["bindings"]) == {"y+conv", "conv"}
    assert [r["prefix"] for r in record["rows"]] == ["conv", "y"]


def test_a_joint_scheme_is_one_rule_of_a_reaction_its_rows_are(tmp_path):
    """Several rules are rows bound apart; another reaction than the rows' is refused, naming
    theirs."""
    mcp = _statements_server(tmp_path)
    for scheme, said in (("source_1() | target_1() @ k, k", "so their scheme is one `>>` rule"),
                         ("source_1() >> None @ k",
                          "is not its rows' reactions added up")):
        out = _call(mcp, "make_changes", {
            "justification": "x", "statements": [_CONV, _BACK], "bindings": {"conv+back": "rev"},
            "mechanisms": [{**_JOINED, "scheme": scheme}]})
        assert out["applied"] is False and said in out["error"], out["error"]


def test_a_joint_binding_names_distinct_rows(tmp_path):
    """A row may be bound alone and joined; a key joining a row twice, and a key naming no row are
    each refused by name."""
    mcp = _statements_server(tmp_path)

    def make(bindings):
        return _call(mcp, "make_changes", {"justification": "x", "statements": [_CONV, _BACK],
                                           "bindings": bindings, "mechanisms": [_JOINED]})

    out = make({"conv": "mass_action", "conv+back": "rev"})
    assert out["applied"] is True, out.get("error")
    # The same rows in another order are the same binding.
    out = _call(mcp, "make_changes", {"justification": "x", "statement_edits": [
        {"op": "rebind", "prefix": "back+conv", "binding": "rev"}]})
    assert out["applied"] is True, out.get("error")
    assert set(_stored_bindings(tmp_path, 1)) == {"conv", "back+conv"}
    out = make({"conv+conv": "rev", "back": "mass_action"})
    assert "`bindings` 'conv+conv' joins no two distinct rows" in out["error"]
    out = make({"conv+back": "rev", "back+conv": "rev"})
    assert "`bindings` ['conv+back', 'back+conv'] join the same rows" in out["error"]
    out = make({"conv+gone": "rev", "back": "mass_action"})
    assert out["error_cause"] == "unbound_binding" and "['conv+gone'] name no row" in out["error"]


def test_a_row_folds_into_two_joint_bindings(tmp_path):
    """GAPDH's row folds into MDH1's and LDH's apart: two reactions, the NAD it carries round to
    each folded out of both."""
    out = _call(_statements_server(tmp_path), "make_changes", {
        "justification": "x",
        "statements": ["g: G3P + NAD -> BPG + NADH by GAPDH", "l: PYR + NADH -> LAC + NAD by LDH",
                       "m: OAA + NADH -> MAL + NAD by MDH1"],
        "bindings": {"g+m": "gm", "g+l": "gl"},
        "mechanisms": [{"statement_type": "Conversion+Conversion", "policy": p, "parameters": ["k"],
                        "scheme": "obj_from_0_0() + obj_from_0_1() >> obj_to_0_0() + obj_to_0_1() "
                                  "@ k"} for p in ("gm", "gl")]})
    assert out["applied"] is True, out.get("error")
    record = _stored_rows(tmp_path, 0)
    assert [r["prefix"] for r in record["rows"]] == ["g", "l", "m"]
    assert {key: b["emission"]["steps"] for key, b in record["bindings"].items()} == {
        "g+m": ["g", "m"], "g+l": ["g", "l"]}


def test_a_row_bound_alone_too_is_refused_under_the_binding_that_is_stuck(tmp_path):
    """`a: A{pS1} -> B` fires nowhere alone, whatever binding `a+b` makes of it."""
    out = _call(_statements_server(tmp_path), "make_changes", {
        "justification": "x", "statements": ["a: A{pS1} -> B", "b: B -> C"],
        "bindings": {"a": "mass_action", "a+b": "fold"},
        "mechanisms": [{"statement_type": "Conversion+Conversion", "policy": "fold",
                        "parameters": ["k"], "scheme": "obj_from_0() >> obj_to_1() @ k"}]})
    assert out["applied"] is False
    assert "which nothing forms" in out["error"] or "never fire" in out["error"], out["error"]


def test_a_chain_too_big_to_sign_says_its_signs_are_its_rates(tmp_path, monkeypatch):
    """Its rows are followed, but the change of its flux has too many terms to add up."""
    monkeypatch.setattr(influence, "_MOST_TERMS", 100)
    influence._known.clear()
    at = range(1, 5)
    rows = [*(f"b{i}: K{i} phosphorylates S at S{i}" for i in at),
            f"z: S{{{', '.join(f'pS{i}' for i in at)}}} phosphorylates T at Y1"]
    key, mcp = "+".join([*(f"b{i}" for i in at), "z"]), _statements_server(tmp_path)
    out = _call(mcp, "make_changes", {
        "justification": "x", "statements": [*rows, "a: A -> B"],
        "bindings": {key: "fold", "a": "mass_action"},
        "mechanisms": [{"statement_type": "+".join(["Phosphorylation"] * 5), "policy": "fold",
                        "parameters": ["k"], "scheme": "T(Y1='u') >> T(Y1='p') @ k" + "".join(
                            f"*amount(enz_{i - 1})" for i in at)}]})
    assert out["applied"] is True, out.get("error")
    said = " ".join(m["message"] for m in out["messages"])
    assert (f"rows of binding {key} make a network too big to work out which way K1, K2, K3, K4 "
            "drive its reaction: recorded by its rate alone") in said
    assert "its rows give" not in said
    assert "activated by K1 (from its rate alone)" in _text(
        mcp, "get_model", {"format": "statements"})


def test_a_chain_of_too_many_forms_says_its_signs_are_its_rates(tmp_path):
    """What its rows make of an input is not followed, so nothing is said of it; the rate's own
    direction is what is recorded, and the answer says so."""
    at = range(1, 8)
    rows = [*(f"b{i}: K{i} phosphorylates S at S{i}" for i in at),
            f"z: S{{{', '.join(f'pS{i}' for i in at)}}} phosphorylates T at Y1"]
    key = "+".join([*(f"b{i}" for i in at), "z"])
    mcp = _statements_server(tmp_path)
    out = _call(mcp, "make_changes", {
        "justification": "x", "statements": [*rows, "a: A -> B"],
        "bindings": {key: "fold", "a": "mass_action"},
        "mechanisms": [{"statement_type": "+".join(["Phosphorylation"] * 8), "policy": "fold",
                        "parameters": ["k"], "scheme": "T(Y1='u') >> T(Y1='p') @ k" + "".join(
                            f"*amount(enz_{i - 1})" for i in at)}]})
    assert out["applied"] is True, out.get("error")
    said = " ".join(m["message"] for m in out["messages"])
    assert f"rows of binding {key} make too many forms to follow" in said
    assert "each input is recorded by its rate alone" in said and "its rows give" not in said
    emission = _stored_rows(tmp_path, 0)["bindings"][key]["emission"]
    assert emission["unfollowed"] and set(emission["derived"].values()) == {"activated_by"}
    assert "activated by K1 (from its rate alone)" in _text(
        mcp, "get_model", {"format": "statements"})


def test_replace_row_rewrites_the_statement_in_place_keeping_its_binding(tmp_path):
    """The claim changes and the maths stays, unless the edit gives a binding too."""
    mcp = _built(tmp_path, [_CONV, _BACK], {"conv": "mass_action", "back": "mass_action k=conv_k"})
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "the way back, with its source",
            "statement_edits": [{"op": "replace_row", "row": "back: B becomes A # [curated] Doe"}],
        },
    )
    assert out["applied"] is True, out.get("error")
    record = _stored_rows(tmp_path, 1)
    assert [r["prefix"] for r in record["rows"]] == ["conv", "back"]
    assert record["rows"][1]["statement"]["evidence"] == [{"source_api": "curated", "text": "Doe"}]
    assert binding_of(record["bindings"]["back"]) == {
        "policy": "mass_action", "parameters": {"k": "conv_k"}}
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "the way back on its own constant again",
            "statement_edits": [
                {"op": "replace_row", "row": "back: B becomes A", "binding": "mass_action"}
            ],
        },
    )
    assert out["applied"] is True, out.get("error")
    assert _stored_bindings(tmp_path, 2)["back"] == {"policy": "mass_action"}


def test_an_edit_that_names_nothing_applies_nothing(tmp_path):
    mcp = _built(tmp_path, [_CONV], {"conv": "mass_action"})
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "edit a row that is not there",
            "statement_edits": [
                {"op": "add_row", "row": _BACK, "binding": "mass_action"},
                {"op": "replace_row", "row": "gone: B becomes A"},
            ],
        },
    )
    assert out["applied"] is False
    assert "`statement_edits[1]` (replace_row): no row 'gone'" in out["error"]
    assert "['back', 'conv']" in out["error"]
    assert not (tmp_path / "prov" / "versions" / "v1").exists()


def test_statement_edits_need_a_model_built_from_statements(tmp_path):
    mcp = _statements_server(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {"justification": "edit nothing", "statement_edits": [{"op": "add_row", "row": _CONV, "binding": "mass_action"}]},
    )
    assert out["applied"] is False
    assert "give the whole model as `statements`" in out["error"]


def test_whole_sets_ride_with_statements_not_with_edits(tmp_path):
    mcp = _built(tmp_path, [_CONV], {"conv": "mass_action"})
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "mixed",
            "statement_edits": [{"op": "add_row", "row": _BACK, "binding": "mass_action"}],
            "seeds": [{"agent": "A", "amount": 1}],
        },
    )
    assert out["applied"] is False and "`set_seed`" in out["error"]


def test_base_version_applies_edits_to_that_versions_rows(tmp_path):
    """The rollback-and-edit path the `model_edits` route has, on the statements route, where it
    was refused before."""
    mcp = _built(tmp_path, [_CONV], {"conv": "mass_action"})
    _call(
        mcp,
        "make_changes",
        {"justification": "v1", "statement_edits": [{"op": "add_row", "row": _BACK, "binding": "mass_action"}]},
    )
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "from v0 instead",
            "base_version": 0,
            "statement_edits": [
                {"op": "add_row", "row": "back2: B becomes A", "binding": "mass_action"}
            ],
        },
    )
    assert out["applied"] is True
    assert [r["prefix"] for r in _stored_rows(tmp_path, 2)["rows"]] == ["conv", "back2"]


def test_a_restore_brings_back_that_versions_rows(tmp_path):
    """After `restore_version(v)`, the rows the session shows and edits are v's, not those of
    the HEAD it left; a version built from model text holds none."""
    mcp = _built(tmp_path, [_CONV], {"conv": "mass_action"})

    def add_row(row):
        edits = [{"op": "add_row", "row": row, "binding": "mass_action"}]
        return _call(mcp, "make_changes", {"justification": row, "statement_edits": edits})

    assert add_row(_BACK)["applied"] is True
    # A server offers the text routes or `statements`, never both: version 2 is model text from a
    # server without the map resuming the store, and a statements server resumes it after.
    antimony = {"justification": "by hand", "antimony": _antimony()}
    assert _call(_server(tmp_path), "make_changes", antimony)["committed"] is True
    mcp = _statements_server(tmp_path)
    _call(mcp, "restore_version", {"version": 0})
    text = _text(mcp, "get_model", {"format": "statements"})
    assert "conv: A becomes B" in text and "back:" not in text
    assert add_row("back2: B becomes A")["applied"] is True
    assert [r["prefix"] for r in _stored_rows(tmp_path, 3)["rows"]] == ["conv", "back2"]
    _call(mcp, "restore_version", {"version": 2})
    out = add_row(_BACK)
    assert out["applied"] is False and "the current model was not" in out["error"]


def test_base_version_takes_whole_statements_too(tmp_path):
    mcp = _built(tmp_path, [_CONV], {"conv": "mass_action"})
    out = _call(
        mcp,
        "make_changes",
        {"justification": "afresh from v0", "base_version": 0, "statements": [_CONV, _BACK],
         "bindings": _MASS_ACTION},
    )
    assert out["applied"] is True


def _two_rates(tmp_path):
    """A fitted statements run: version 0 with the saturating rate, HEAD (version 1) with a
    steeper one. Returns the server and version 0's row."""
    entity_map = tmp_path / "entities.json"
    entity_map.write_text(_BASE_ENTITY_MAP.format(extra=""))
    mcp = create_server(
        str(YAML_PATH),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
        auto_fit=True,
        entity_map=str(entity_map),
    )
    row = _statement_row()
    steeper = {**_SATURATING, "policy": "steeper",
               "scheme": "source() >> target() @ vmax / (K + amount(source)^2)"}
    v0 = {"statements": [row], "bindings": {"conv": "saturating"}, "mechanisms": [_SATURATING]}
    _call(mcp, "make_changes", {"justification": "v0", "n_starts": 2, **v0})
    v1 = _call(
        mcp,
        "make_changes",
        {
            "justification": "v1",
            "statement_edits": [{"op": "rebind", "prefix": "conv", "binding": "steeper"}],
            "mechanisms": [steeper],
            "n_starts": 2,
        },
    )
    assert v1["version"] == 1, v1["message"]
    return mcp, row


def test_a_base_version_fork_from_an_earlier_version_is_fitted(tmp_path):
    """A fork from version 0 while HEAD holds another rate is no duplicate of HEAD. The de-dup's
    fingerprint saw no rate (each is an assignment rule the rate law multiplies), so the fork came
    back as HEAD's duplicate and was never fitted. Its rate is one neither version has."""
    mcp, row = _two_rates(tmp_path)
    other = {**_SATURATING, "policy": "other",
             "scheme": "source() >> target() @ vmax * K / (K + amount(source))"}
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "from v0, another rate",
            "base_version": 0,
            "statement_edits": [{"op": "rebind", "prefix": "conv", "binding": "other"}],
            "mechanisms": [other],
            "n_starts": 2,
        },
    )
    assert out["committed"] is True and out["version"] == 2, out["message"]


def test_a_base_version_fork_that_changes_nothing_is_refused_as_that_version(tmp_path):
    """Version 0's own rows again, from version 0: version 0 stands for them, so nothing is
    fitted and HEAD stays where it was."""
    mcp, row = _two_rates(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {"justification": "v0 again", "base_version": 0, "statements": [row],
         "bindings": {"conv": "saturating"}, "n_starts": 2},
    )
    assert out["applied"] is False and "identical to v0" in out["error"], out["message"]
    assert out["version"] == 1


def test_a_refit_of_a_statements_version_keeps_its_rows(tmp_path):
    """Version 0 refitted while HEAD holds another rate: version 0's model and rows, not HEAD's."""
    mcp, _ = _two_rates(tmp_path)
    harder = {"justification": "v0, harder", "base_version": 0, "n_starts": 3}
    out = _call(mcp, "make_changes", harder)
    assert out["committed"] is True and out["version"] == 2, out["message"]
    assert _stored_rows(tmp_path, 2)["rows"] == _stored_rows(tmp_path, 0)["rows"]
    assert _meta(tmp_path, 2)["structure_hash"] == _meta(tmp_path, 0)["structure_hash"]


def test_on_the_statements_route_the_refusals_name_its_own_routes(tmp_path):
    """Told "nothing to do — give `model_edits` ... `antimony`", an agent whose model was built
    from statements wrote Antimony."""
    mcp = _built(tmp_path, [_CONV], {"conv": "mass_action"})
    out = _call(mcp, "make_changes", {"justification": "nothing"})
    assert "`statements`" in out["error"] and "`statement_edits`" in out["error"]
    assert "`antimony`" not in out["error"]
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "both",
            "statements": [_CONV],
            "bindings": {"conv": "mass_action"},
            "statement_edits": [{"op": "add_row", "row": _BACK, "binding": "mass_action"}],
        },
    )
    assert "`statement_edits` for a change to the current rows" in out["error"]
    out = _call(mcp, "make_changes", {"justification": "bare", "base_version": 0})
    assert "`statement_edits`" in out["error"] and "`antimony`" not in out["error"]


def test_the_route_says_nothing_is_bound_when_the_map_is_empty(tmp_path):
    """With an empty map the route's paragraph said the observables and inputs were bound by it,
    and told the agent to name agents as the map does: a map with nothing in it."""
    from petab_mcp.server import _make_changes_statements_doc

    assert "bound by the problem's entity map" in _make_changes_statements_doc(bound=True)
    unbound = _make_changes_statements_doc(bound=False)
    assert "NOTHING is bound" in unbound and "entity map" not in unbound
    entity_map = tmp_path / "entities.json"
    entity_map.write_text("{}")
    mcp = create_server(
        str(YAML_PATH),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
        auto_fit=False,
        entity_map=str(entity_map),
    )
    tools = asyncio.run(mcp.list_tools())
    description = next(t for t in tools if t.name == "make_changes").description
    assert "NOTHING is bound" in description and "`statement_edits`" in description
    assert "statement_edits" in _make_changes_schema(mcp)


# -- readouts, bindings and written mechanisms -------------------------------------------
def _readout_server(tmp_path, extra=""):
    """The toy with its observable reading a blinded `readout_B`, and an empty entity map: a
    blinded problem on the statements route. ``extra`` adds observable rows."""
    import shutil

    data = tmp_path / "toy"
    shutil.copytree(YAML_PATH.parent, data)
    (data / "observables.tsv").write_text(
        "observableId\tobservableFormula\tnoiseFormula\nobs_B\treadout_B\tsigma_B\n" + extra
    )
    entity_map = tmp_path / "entities.json"
    entity_map.write_text("{}")
    return create_server(
        str(data / "problem.yaml"),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
        auto_fit=False,
        entity_map=str(entity_map),
    )


def test_a_readout_may_read_an_amount_in_place(tmp_path):
    mcp = _readout_server(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "A becomes B, measured as B",
            "statements": [_CONV],
            "bindings": {"conv": "mass_action"},
            "readouts": {"readout_B": "scale_B*amount(B)"},
        },
    )
    assert out["applied"] is True
    stored = _stored_rows(tmp_path, 0)
    assert stored["readouts"] == {"readout_B": "scale_B*amount(B)"} and stored["amounts"] == {}


def _set_readout(mcp, readout, formula):
    edit = {"op": "set_readout", "readout": readout, "formula": formula}
    out = _call(mcp, "make_changes", {"justification": formula, "statement_edits": [edit]})
    assert out["applied"] is True, out.get("error")


def _amount_symbols(mcp):
    """The current model's `amount_*` species, its `amount_*` parameters, and the `amount_*`
    rows its parameter table estimates."""
    import libsbml

    model = libsbml.readSBMLFromString(_text(mcp, "get_model", {"format": "sbml"})).getModel()
    rows = _call(mcp, "get_parameters", {})["result"]
    return (
        {s.getId() for s in model.getListOfSpecies() if s.getId().startswith("amount_")},
        {p.getId() for p in model.getListOfParameters() if p.getId().startswith("amount_")},
        {r["parameterId"] for r in rows if r.get("estimate") and r["parameterId"].startswith("amount_")},
    )


def test_an_amount_read_in_place_keeps_its_name_across_edits(tmp_path):
    """Each edit re-writing `amount(B)` minted the next name (amount_B_2, amount_B_3), and the
    record kept them all."""
    mcp = _readout_server(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {"justification": "v0", "statements": [_CONV], "bindings": {"conv": "mass_action"},
         "readouts": {"readout_B": "scale_B*amount(B)"}},
    )
    assert out["applied"] is True
    _set_readout(mcp, "readout_B", "scale_B*amount(B) + offset")
    _set_readout(mcp, "readout_B", "scale_B*(amount(B) + offset)")
    assert _amount_symbols(mcp) == ({"amount_B"}, set(), set())
    assert _stored_rows(tmp_path, 2)["amounts"] == {}


def test_an_amount_no_readout_reads_is_gone(tmp_path):
    mcp = _readout_server(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {"justification": "v0", "statements": [_CONV], "bindings": {"conv": "mass_action"},
         "readouts": {"readout_B": "scale_B*amount(B)"}},
    )
    assert out["applied"] is True
    _set_readout(mcp, "readout_B", "scale_B*amount(A)")
    assert _amount_symbols(mcp) == ({"amount_A"}, set(), set())


def test_a_readout_left_alone_still_reads_the_species(tmp_path):
    """Re-writing one of two readouts of a species gave the species a new name, and the other
    readout, still reading the old name, read a parameter fitted in place of the species."""
    mcp = _readout_server(tmp_path, "obs_C\treadout_C\tsigma_B\n")
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "v0",
            "statements": [_CONV],
            "bindings": {"conv": "mass_action"},
            "readouts": {"readout_B": "scale_B*amount(B)", "readout_C": "amount(B)"},
        },
    )
    assert out["applied"] is True
    _set_readout(mcp, "readout_C", "amount(B)/scale_C")
    assert _amount_symbols(mcp) == ({"amount_B"}, set(), set())


def test_a_readout_that_reads_no_amount_is_refused(tmp_path):
    """A readout of parameters alone measures nothing the model does, and its flat fit could
    still be the best a run reached."""
    mcp = _readout_server(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "a constant readout",
            "statements": [_CONV],
            "bindings": {"conv": "mass_action"},
            "readouts": {"readout_B": "k_level/(k_level + 1)"},
        },
    )
    assert out["applied"] is False and "reads no amount" in out["error"]


def test_a_readout_that_is_a_number_is_not_refused(tmp_path):
    """A number is no parameter the fit tunes: Lucarelli's reference reads the SMAD3 in a SMAD2
    pull-down as all doubly phosphorylated, `readout_S2IP_ppS3 := 1`, and its statements were
    refused for it (PEtabAgentBench#23). `time` alone still reads no amount."""
    mcp = _readout_server(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {"justification": "a constant readout", "statements": [_CONV], "bindings": {"conv": "mass_action"},
         "readouts": {"readout_B": "1"}},
    )
    assert out["applied"] is True, out.get("error")
    out = _call(
        mcp,
        "make_changes",
        {"justification": "a clock", "statements": [_CONV], "bindings": {"conv": "mass_action"},
         "readouts": {"readout_B": "time"}},
    )
    assert out["applied"] is False and "reads no amount" in out["error"]


def test_a_readout_no_observable_reads_is_refused(tmp_path):
    mcp = _readout_server(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "an extra readout",
            "statements": [_CONV],
            "bindings": {"conv": "mass_action"},
            "readouts": {"readout_B": "amount(B)", "readout_drugs": "amount(A)"},
        },
    )
    assert out["applied"] is False
    assert "['readout_drugs'] are read by no observable" in out["error"]
    assert "['readout_B']" in out["error"]


def test_a_binding_may_scale_the_parameter_it_replaces(tmp_path):
    """`k=conv_k*slow`, a binding that scales the constant it replaces, recursed without bottom:
    the binding's expression was redirected into itself."""
    mcp = _built(tmp_path, [_CONV], {"conv": "mass_action"})
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "the conversion slowed by a factor",
            "statement_edits": [
                {"op": "rebind", "prefix": "conv", "binding": "mass_action k=conv_k*slow"}
            ],
        },
    )
    assert out["applied"] is True, out.get("error")
    rows = {r["parameterId"] for r in _call(mcp, "get_parameters", {})["result"]}
    assert {"conv_k", "slow"} <= rows


def test_a_rate_that_reverses_its_chain_is_refused(tmp_path):
    """A rate rising with what its statement said inhibits it was recorded as an activator. The
    sign is the folded row's statement's, which the rate law keeps: a rate moving against it is
    refused."""
    out = _call(
        _statements_server(tmp_path),
        "make_changes",
        {
            "justification": "C slows A becoming B",
            "statements": ["x: C inhibits A", "conv: A{activity:on} becomes B"],
            "bindings": {"x+conv": "inhibited"},
            "mechanisms": [{"statement_type": "Inhibition+PopulationTransition",
                            "policy": "inhibited", "parameters": ["k"],
                            "scheme": "obj() >> target() @ k*amount(subj)"}],
        },
    )
    assert out["applied"] is False and out["error_cause"] == "malformed_mechanism"
    assert ("binding 'x+conv': its rows support only `inhibited by C`: by all of them, C lowers "
            "the reaction, but its rate never falls as C rises") in out["error"]


def test_a_regulator_enters_through_a_row_of_its_own(tmp_path):
    """PEtab-MCP#122: `A becomes B` bound `inhibited inh:=C` read C in its rate while its statement,
    and its English, named only A and B. What C does is a row of its own, joined to the row it
    slows, and the rate reads it by its role."""

    def change(name, rows, bindings, *mechanisms):
        (tmp_path / name).mkdir()
        mcp = _statements_server(tmp_path / name)
        out = _call(
            mcp,
            "make_changes",
            {"justification": "C slows A becoming B", "statements": rows, "bindings": bindings,
             "mechanisms": list(mechanisms)},
        )
        return mcp, out

    _, unnamed = change("unnamed", ["conv: A becomes B"], {"conv": "inhibited"}, {
        "statement_type": "PopulationTransition", "policy": "inhibited",
        "scheme": "source() >> target() @ k*Ki/(Ki + amount(C()))", "parameters": ["k", "Ki"]})
    assert unnamed["applied"] is False
    assert "mechanism 'inhibited' reads C, which its statement does not name" in unnamed["error"]
    _, modifier = change("modifier", ["conv: A becomes B"], {"conv": "mass_action inh:=C"})
    assert "`inh:=` binds nothing" in modifier["error"]
    mcp, joined = change("joined", ["x: C inhibits A", "conv: A{activity:on} becomes B"],
                         {"x+conv": "inhibited"}, {
        "statement_type": "Inhibition+PopulationTransition", "policy": "inhibited",
        "scheme": "obj() >> target() @ k*Ki/(Ki + amount(subj))", "parameters": ["k", "Ki"]})
    assert joined["applied"] is True, joined.get("error")
    rows = _text(mcp, "get_model", {"format": "statements"})
    assert ("x: C inhibits A\nconv: A{activity:on} becomes B\n"
            "binding x+conv: inhibited; inhibited by C") in rows


#: C phosphorylating E and dephosphorylating it again, E then phosphorylating A: folded into one
#: rate (`r1+r2+r3`), C makes the catalyst and takes it away, so the chain implies `modulated by
#: C`, an input only its rate signs. `_ALSO_MODULATED` is a second such chain, through F.
_MODULATED = ["r1: C phosphorylates E at S1", "r2: C dephosphorylates E at S1",
              "r3: E{pS1} phosphorylates A at S3"]
_ALSO_MODULATED = ["s1: C phosphorylates F at S1", "s2: C dephosphorylates F at S1",
                   "s3: F{pS1} phosphorylates B at S3"]


def _modulated(rate, *parameters):
    """The joint mechanism `fold` of a `_MODULATED` chain at ``rate`` (C is `enz_0`)."""
    return {"statement_type": "Phosphorylation+Dephosphorylation+Phosphorylation",
            "policy": "fold", "parameters": list(parameters),
            "scheme": f"sub_2(mod_2='off') >> sub_2(mod_2='on') @ {rate}"}


def _emission(tmp_path, version):
    """The emission of the binding of row `r3` in version ``version``'s statements record."""
    (binding,) = [b for key, b in _stored_rows(tmp_path, version)["bindings"].items()
                  if "r3" in key.split("+")]
    return binding["emission"]


def test_an_unsigned_input_takes_the_direction_its_rate_proves(tmp_path):
    """`modulated_by` dodged the direction check, so a claim could say less than its maths. A
    chain implying it is accepted, and the direction its rate proves is kept beside what it
    implies: in the version's record and on its binding in `get_model`, whose rows read back as
    written."""
    mcp = _statements_server(tmp_path)
    out = _call(mcp, "make_changes", {"justification": "C changes what E does",
                                      "statements": _MODULATED, "bindings": {"r1+r2+r3": "fold"},
                                      "mechanisms": [
                                          _modulated("k/(1 + amount(enz_0)/K)", "k", "K")]})
    assert out["applied"] is True, out.get("error")
    rows = _text(mcp, "get_model", {"format": "statements"})
    assert ("\n".join(_MODULATED)
            + "\nbinding r1+r2+r3: fold; modulated by C (inhibited, from its rate)") in rows
    emission = _emission(tmp_path, 0)
    assert [a["name"] for a in emission["implied"]["modulated_by"]] == ["C"]
    assert emission["derived"] == {"modulated_by_0": "inhibited_by"}


def test_the_result_names_the_rows_whose_rate_signs_an_input(tmp_path):
    """The agent sees each change where it sees what the edit did: one warning per edit, naming
    every row whose rate records an input otherwise than its chain implies, and asking it to
    reconsider."""
    out = _call(
        _statements_server(tmp_path),
        "make_changes",
        {"justification": "C changes what E and F do",
         "statements": [*_MODULATED, *_ALSO_MODULATED],
         "bindings": {"r1+r2+r3": "fold", "s1+s2+s3": "fold"},
         "mechanisms": [_modulated("k/(1 + amount(enz_0)/K)", "k", "K")]},
    )
    assert out["applied"] is True, out.get("error")
    signed = [m["message"] for m in out["messages"] if "its rows give `" in m["message"]]
    assert len(signed) == 1, signed
    assert signed[0].startswith(
        "`r1+r2+r3, s1+s2+s3`: its rows give `modulated by C`, and its rate never rises as C "
        "rises, so it reads as `inhibited by C`. "
        "Check that each mechanism does what you meant; if not, rewrite its rate."
    )


#: Never negative whatever `a` (a rate law that can go negative claims no direction).
_LIN = _modulated("k*exp(a*amount(enz_0))", "k", "a")


def test_a_bound_edit_signs_a_rows_regulators_again(tmp_path):
    """review of #128: `k*(1 + a*C)` was signed once, `a` taken positive, so `activated by C`
    stood after an edit let `a` go negative. Each version's kinds are its own bounds' (here
    `k*exp(a*C)`)."""
    mcp = _statements_server(tmp_path)
    out = _call(mcp, "make_changes", {"justification": "C speeds it", "statements": _MODULATED,
                                      "bindings": {"r1+r2+r3": "fold"}, "mechanisms": [_LIN]})
    assert out["applied"] is True, out.get("error")
    assert _emission(tmp_path, 0)["derived"] == {"modulated_by_0": "activated_by"}
    out = _call(mcp, "make_changes", {"justification": "C slows it after all", "parameters": [
        {"parameter_id": "r1_r2_r3_a", "lower_bound": -1.0, "upper_bound": -0.01, "scale": "lin"}]})
    assert out["applied"] is True, out.get("error")
    assert _emission(tmp_path, 1)["derived"] == {"modulated_by_0": "inhibited_by"}
    said = "`r1+r2+r3`: its rows give `modulated by C`, and its rate never rises as C rises"
    assert any(m["message"].startswith(said) for m in out["messages"])
    # In the edit's own event too, where the audit trail reads it.
    events = [json.loads(line) for line in (tmp_path / "prov" / "provenance.jsonl").read_text().splitlines()]
    (edit,) = [e for e in events if e.get("type") == "edit" and e.get("args", {}).get("parameters")]
    assert any(w.startswith(said) for w in edit["warnings"])


def test_an_edit_reports_only_the_rows_it_touches(tmp_path):
    """review of #128, t1: under `statement_edits` every row whose rate records a kind was
    reported again, by its index in the new set, at each edit."""
    mcp = _statements_server(tmp_path)
    out = _call(mcp, "make_changes", {
        "justification": "x", "mechanisms": [_modulated("k/(1 + amount(enz_0)/K)", "k", "K")],
        "statements": ["aa: A becomes B", *_MODULATED],
        "bindings": {"aa": "mass_action", "r1+r2+r3": "fold"}})
    assert out["applied"] is True, out.get("error")

    def said(out):
        return [m["message"] for m in out["messages"] if "its rows give `" in m["message"]]

    assert said(out)[0].startswith("`r1+r2+r3`: its rows give")
    out = _call(mcp, "make_changes", {"justification": "y", "statement_edits": [
        {"op": "add_row", "row": "back: B becomes A", "binding": "mass_action"}]})
    assert out["applied"] is True, out.get("error")
    assert said(out) == []
    out = confirmed(lambda: _call(mcp, "make_changes", {"justification": "z", "statement_edits": [
        {"op": "remove_row", "prefix": "aa"},
        *({"op": "add_row", "row": row} for row in _ALSO_MODULATED),
        {"op": "rebind", "prefix": "s1+s2+s3", "binding": "fold"}]}))
    assert out["applied"] is True, out.get("error")
    (message,) = said(out)
    assert message.startswith("`s1+s2+s3`: its rows give")


@pytest.mark.parametrize(
    "rows, bindings, match",
    [
        # review of #128, a_crossbind: a binding read another row's rate, and with it that row's
        # inputs, unnamed in this one.
        (["inh: A becomes B", "act: B becomes A"], {"inh": "rated k=act_rate0_0", "act": "rated"},
         r"binds 'inh_k' over 'act_rate0_0', an expression the model builds"),
        # t10: a binding naming a regulator minted a parameter of that name.
        (["r1: A becomes B"], {"r1": "mass_action k=k0*inhibited_by"},
         r"binds 'r1_k' over 'inhibited_by', the name a chain's net rate reads an implied "
         r"regulator by"),
    ],
)
def test_a_binding_reads_parameters_only(tmp_path, rows, bindings, match):
    mechanisms = [
        {"statement_type": "PopulationTransition", "policy": "rated",
         "scheme": "source() >> target() @ k*amount(source)", "parameters": ["k"]},
    ]
    out = _call(_statements_server(tmp_path), "make_changes",
                {"justification": "x", "statements": rows, "bindings": bindings,
                 "mechanisms": mechanisms})
    assert out["applied"] is False
    assert re.search(match, out["error"]), out["error"]


def test_an_unknown_activity_names_the_modification_tags():
    """`A{mod:on}` (a scheme's site, written in a row) built an activity named "mod"."""
    from petab_mcp import notation

    with pytest.raises(notation.NotationError, match="unknown activity 'mod'"):
        notation.parse_agent("A{mod:on}")


def test_an_undefined_readout_is_remedied_in_the_routes_own_terms(tmp_path):
    """On the statements route a readout is given in `readouts`; the assignment-rule remedy sent
    agents to an Antimony op their editor does not take."""
    mcp = _readout_server(tmp_path)
    out = _call(mcp, "make_changes", {"justification": "no readout", "statements": [_CONV],
                                      "bindings": {"conv": "mass_action"}})
    assert out["applied"] is False
    assert "in `readouts`" in out["error"] and "set_assignment" not in out["error"]


def test_a_failed_fit_names_the_points_a_readout_leaves_undefined():
    """`pA/(pA + pB)` with both starting at 0 is 0/0 at t=0; every start of the hierarchical fit
    failed, and the refusal named only two other causes."""
    import types

    import libsbml
    import pandas as pd

    from petab_mcp.fitting import _undefined_points

    doc = libsbml.SBMLDocument(3, 2)
    sm = doc.createModel()
    rule = sm.createAssignmentRule()
    rule.setVariable("readout_r")
    rule.setMath(libsbml.parseL3Formula("pA/(pA + pB)"))
    session = types.SimpleNamespace(
        problem=types.SimpleNamespace(
            observable_df=pd.DataFrame(
                {"observableFormula": ["100*readout_r", "readout_p"]},
                index=pd.Index(["r", "p"], name="observableId"),
            ),
            model=types.SimpleNamespace(sbml_model=sm),
        )
    )
    records = [
        {"observable_id": "r", "time": 0.0, "measurement": 14.7, "simulation": None},
        {"observable_id": "r", "time": 2.5, "measurement": 15.0, "simulation": 0.4},
        {"observable_id": "p", "time": 0.0, "measurement": 1.0, "simulation": 0.0},
    ]
    text = _undefined_points(session, records)
    assert text == "`r` at t=0; it reads `readout_r := pA / (pA + pB)`"
    # Nothing simulated: an integration failure, the other message's case.
    assert _undefined_points(session, [dict(r, simulation=None) for r in records]) == ""


# -- rates, rules and readouts written in the row notation --------------------------
def test_a_scheme_rate_reads_a_molecule_written_in_the_row_notation(tmp_path):
    """A feedback written `amount(A{pS10})` in a scheme's rate did not parse: the notation's
    braces are no Python."""
    mcp = _statements_server(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "A becomes B, slowed by its own phosphorylated form",
            "statements": ["conv: A becomes B", "ap: A is phosphorylated at S10"],
            "bindings": {"conv": "fb", "ap": "basal"},
            "mechanisms": [
                {
                    "statement_type": "PopulationTransition",
                    "policy": "fb",
                    "scheme": "source() >> target() @ k/(1 + amount(A{pS10})/K_fb)",
                    "parameters": ["k", "K_fb"],
                }
            ],
        },
    )
    assert out["applied"] is True, out.get("error")
    rows = {r["parameterId"] for r in _call(mcp, "get_parameters", {})["result"]}
    assert {"conv_k", "conv_K_fb"} <= rows


def test_a_rate_that_does_not_read_says_how_one_is_written():
    from petab_mcp import schemes
    from petab_mcp.errors import MechanismError

    with pytest.raises(MechanismError, match="the molecule written as in a row"):
        schemes._rate("k*amount(A{pS10}")


def test_a_rule_that_never_fires_names_the_form_nothing_makes(tmp_path):
    """A row moving a form out of a compartment nothing puts it in never fires, and the refusal
    only said that such forms exist."""
    mcp = _statements_server(tmp_path)
    out = _call(
        mcp,
        "make_changes",
        {
            "justification": "A moves out of the nucleus, which it never enters",
            "statements": ["conv: A becomes B", "out: A{@nucleus} moves from nucleus to cytoplasm"],
            "bindings": {"conv": "mass_action", "out": "default"},
        },
    )
    assert out["applied"] is False
    assert "nothing forms out: A(" in out["error"] and "nucleus" in out["error"]
    # round twenty-four: the bound form the row takes, not its free catalyst.
    out = _call(mcp, "make_changes", {
        "justification": "x",
        "statements": ["conv: A becomes B", "a: RAF phosphorylates MEK{!KSR} at S218"],
        "bindings": {"conv": "mass_action", "a": "w"},
        "mechanisms": [{"statement_type": "Phosphorylation", "policy": "w", "parameters": ["kc"],
                        "scheme": "enz() + sub(mod='off') >> enz() + sub(mod='on') @ kc"}],
    })
    assert "nothing forms a: MEK(ksr=ANY, S218='u')" in out["error"]


def test_a_readout_given_as_a_bare_pattern_is_its_amount():
    """`"readout_pA": "A{pS10}"` was refused as no formula."""
    from petab_mcp.operations import _readout_amounts

    readouts, amounts = _readout_amounts({"readout_pA": "A{pS10}"}, None)
    assert readouts == {"readout_pA": "amount_A_pS10"}
    assert amounts == {"amount_A_pS10": "A{pS10}"}


def test_amount_names_keep_the_notations_negations():
    from petab_mcp.operations import _readout_amounts

    readouts, amounts = _readout_amounts({"r": "amount(S{pY694}) + amount(S{-pY694})"}, None)
    assert sorted(amounts) == ["amount_S_no_pY694", "amount_S_pY694"]


def test_an_amount_in_place_reads_the_amount_that_holds_its_pattern():
    """A pattern is named by the agent it reads, however it is spelled."""
    from petab_mcp.operations import _readout_amounts

    readouts, amounts = _readout_amounts(
        {"r": "amount(S{@nucleus, pY694}) / amount( S{pY694,@nucleus} )"},
        {"pS_nuc": "S{pY694, @nucleus}"},
    )
    assert readouts == {"r": "pS_nuc / pS_nuc"} and list(amounts) == ["pS_nuc"]


def test_a_server_amount_name_no_amount_holds_is_refused():
    """Read where no `amount(...)` names it, `amount_B` would be a parameter fitted in place of B."""
    from petab_mcp.operations import _readout_amounts

    with pytest.raises(OperationError, match=r"\['amount_B'\]"):
        _readout_amounts({"r": "scale*amount_B + amount(A)"}, None)
    assert _readout_amounts({"r": "amount_B + amount(B)"}, None)[0] == {"r": "amount_B + amount_B"}


def test_translocates_is_moves():
    from petab_mcp import notation

    row = notation.parse("imp: S{pY694} translocates from cytoplasm to nucleus")
    assert row["statement"]["type"] == "Translocation"
    assert row["statement"]["to_location"] == "nucleus"


# -- spellings and names a build cannot hold ---------------------------------------------------
def _refusal(mcp, rows, bindings, **args):
    args = {"justification": "x", "statements": rows, "bindings": bindings, **args}
    out = _call(mcp, "make_changes", args)
    assert out["applied"] is False, out
    return out["error"]


def test_an_agent_writes_each_of_its_sites_once(tmp_path):
    """INDRA gives an agent one site per residue and per partner name. `A{!B, !B}` crashed the
    assembly raw (PySB's DanglingBondError), `A{!B, ~B}` failed in BioNetGen, `A{mut:V600E,
    mut:V600K}` was told nothing forms it, and `A{pS1, -pS1}`, `A{kinase:on, kinase:off}` and
    `A{@nucleus, @cytoplasm}` built one of the two without a word."""
    mcp = _statements_server(tmp_path)
    for agent, said in [
        ("A{!B, !B}", "writes A's partner B 2 times"),
        ("A{!B, ~B}", "writes A's partner B 2 times"),
        ("A{pS1, -pS1}", "writes A's site S1 2 times"),
        ("A{mut:V600E, mut:V600K}", "writes A's site V600 2 times"),
        ("A{kinase:on, kinase:off}", "a second activity"),
        ("A{@nucleus, @cytoplasm}", "a second location"),
    ]:
        rows = [f"z: {agent} -> A + B + B", "q: A binds B"]
        assert said in _refusal(mcp, rows, {"z": "mass_action", "q": "indra_default"}), agent


def test_a_complex_member_written_bound_to_its_partner_is_refused(tmp_path):
    """`A{!B} binds B` built the free binding and dropped the `!B`."""
    mcp = _statements_server(tmp_path)
    for row, partner in [("q: A{!B} binds B", "B"), ("q: A{!A} binds A", "A")]:
        said = f"`members[0]` (A) is written bound to {partner}, which it binds"
        assert said in _refusal(mcp, [row], {"q": "indra_default"})


def test_two_rows_binding_one_pair_in_two_forms_are_refused(tmp_path):
    """INDRA names a dissociation by its agents alone, so the later of `A binds B` and
    `A binds B{pS1}` built no `A_B_dissociate`, and its `kr` was dropped: which row kept the
    off-rate depended on their order."""
    mcp = _statements_server(tmp_path)
    rows = ["q: A binds B", "z: A binds B{pS1}", "k: K phosphorylates B at S1"]
    bindings = dict.fromkeys(["q", "z", "k"], "indra_default")
    for later, first in [("z", "q"), ("q", "z")]:
        said = f"row '{later}': Complex under 'indra_default' builds ['A_B_dissociate'], which rows"
        assert f"{said} ['{first}'] build already" in _refusal(mcp, rows, bindings)
        rows = [rows[1], rows[0], rows[2]]


def test_an_amount_is_named_apart_from_what_the_model_and_the_problem_hold(tmp_path):
    """An amount takes the id of the species it reads. Named as an id the build holds (a row's
    `z_k`, the compartment, a species, the model), it failed in libSBML raw; as a parameter the
    problem ships (`sigma_B`) or a name Antimony reserves (`pi`), it applied, and the noise
    parameter was dropped or the readout read the constant."""
    mcp = _readout_server(tmp_path)
    for name, said in [
        ("z_k", "`z_k` is its parameter"),
        ("default", "`default` is its compartment"),
        ("__s1", "`__s1` is its species"),
        ("statements", "`statements` is its model"),
        ("inf", "`inf` is a reserved Antimony/SBML name"),
        ("pi", "`pi` is a reserved Antimony/SBML name"),
        ("sigma_B", "`sigma_B` is a parameter the problem ships"),
    ]:
        error = _refusal(mcp, ["z: A -> X"], {"z": "mass_action"}, amounts={name: {"name": "A"}},
                         readouts={"readout_B": f"2*{name}"})
        assert said in error and "name the amount apart" in error, error


def test_an_empty_map_names_the_held_inputs_and_binds_nothing_else(tmp_path):
    """With an empty map the server holds an input to its protocol, and the route's paragraph
    says so, without claiming the map binds the observables."""
    shutil.copytree(YAML_PATH.parent, tmp_path / "problem")
    (tmp_path / "problem" / "inputs.tsv").write_text(
        "inputId\tformula\tconditionInputs\nA\tpiecewise(1, time <= 5, 0)\t\n"
    )
    entity_map = tmp_path / "entities.json"
    entity_map.write_text("{}")
    mcp = create_server(
        str(tmp_path / "problem" / "problem.yaml"),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
        auto_fit=False,
        entity_map=str(entity_map),
    )
    description = next(t for t in asyncio.run(mcp.list_tools()) if t.name == "make_changes").description
    assert "NOTHING is bound" in description
    assert "`A` is HELD to the experiment's protocol, `A = piecewise(1, time <= 5, 0)`" in description


def _concurrently(monkeypatch, mcp, *calls):
    """The ``make_changes`` calls, each on its own thread, each pausing after it builds its
    statements until every other has built too (or 3 s pass). Each takes the session lock in turn,
    as a call does that arrives just as another takes it: the refusal of a call arriving during
    another's fit (``fit_in_progress``, tests/test_multistart.py) is turned off here."""
    import threading

    monkeypatch.setattr(PetabSession, "change", lambda session: session.lock)
    barrier = threading.Barrier(len(calls), timeout=3)
    build = O.statements_to_antimony

    def paused(*args, **kwargs):
        built = build(*args, **kwargs)
        try:
            barrier.wait()
        except threading.BrokenBarrierError:  # the other call waits on the session lock
            pass
        return built

    monkeypatch.setattr(O, "statements_to_antimony", paused)
    results = [None] * len(calls)

    def run(i):
        results[i] = _call(mcp, "make_changes", calls[i])

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(calls))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


def test_concurrent_calls_keep_every_mechanism_they_write(tmp_path, monkeypatch):
    """Both calls built from the registry as it was before either committed: of two written
    mechanisms one was lost, and two definitions of one name both committed."""
    mcp = _statements_server(tmp_path)
    other = {**_SATURATING, "policy": "hill",
             "scheme": "source() >> target() @ vmax * amount(source) / (K + amount(source))"}
    calls = [
        {"justification": m["policy"], "statements": [_statement_row()],
         "bindings": {"conv": m["policy"]}, "mechanisms": [m]}
        for m in (_SATURATING, other)
    ]
    assert all(out["applied"] for out in _concurrently(monkeypatch, mcp, *calls))
    rows = [{**_statement_row(), "prefix": p} for p in ("saturating", "hill")]
    both = _call(mcp, "make_changes", {"justification": "both", "statements": rows,
                                       "bindings": {p: p for p in ("saturating", "hill")}})
    assert both["applied"] is True, both.get("error")

    (tmp_path / "redefined").mkdir()
    mcp = _statements_server(tmp_path / "redefined")
    # Valid on its own: a definition that drops `K` is malformed, refused first when it wins the lock.
    changed = {**_SATURATING,
               "scheme": "source() >> target() @ 2 * vmax / (K + amount(source))"}
    calls = [{**call, "mechanisms": [m]} for call, m in zip(calls, (_SATURATING, changed))]
    calls[1]["statements"], calls[1]["bindings"] = calls[0]["statements"], calls[0]["bindings"]
    outs = _concurrently(monkeypatch, mcp, *calls)
    assert sorted(bool(out["applied"]) for out in outs) == [False, True]
    assert [out.get("error_cause") for out in outs if not out["applied"]] == ["mechanism_redefined"]


def test_concurrent_statement_edits_keep_each_others_rows(tmp_path, monkeypatch):
    """Both edits read HEAD's rows before either committed, so the later commit dropped the
    row the earlier one added."""
    mcp = _built(tmp_path, [_CONV], {"conv": "mass_action"})
    calls = [
        {"justification": p, "statement_edits": [
            {"op": "add_row", "row": f"{p}: B becomes A", "binding": "mass_action"}]}
        for p in ("back", "back2")
    ]
    assert all(out["applied"] for out in _concurrently(monkeypatch, mcp, *calls))
    text = _text(mcp, "get_model", {"format": "statements"})
    assert "conv: A becomes B" in text and all(f"{p}: B becomes A" in text for p in ("back", "back2"))


def test_a_result_names_the_version_it_was_applied_to_and_the_best(tmp_path):
    """PEtab-MCP#282: a change applies to the working model unless `base_version` names another,
    and agents assumed it was the best. Each result says which it was applied to and which is the
    best. An explicit `base_version` off the best is the agent's choice and draws no warning
    (#341)."""
    mcp = _server(tmp_path, auto_fit=True)

    def k1(lb, ub, **call):
        box = [{"parameter_id": "k1", "lower_bound": lb, "upper_bound": ub}]
        return _call(mcp, "make_changes", {"parameters": box, "n_starts": 2, **call})

    out = k1(1e-3, 2e-3, antimony=_antimony(), justification="k1 boxed in")
    assert out["message"] == "Change applied to the loaded problem and saved as v0; best is v0."
    out = k1(1e-3, 1e3, justification="let k1 go")  # the data need k1 ~ 0.5
    assert out["message"] == "Change applied to v0 and saved as v1; best is v1."
    out = k1(1e-3, 3e-3, justification="k1 boxed in again", base_version=0)
    assert out["message"] == "Change applied to v0 and saved as v2; best is v1."
    assert not [m for m in out["messages"] if "not the best" in m["message"]]
    # The fitted values moved against the base sent, v0, not HEAD v1 (#341).
    assert "vs v0, which v2 was made from" in out["fitted_parameters_note"]

    # PEtab-MCP#330: HEAD v2 is not the best, and a call without `base_version` would fit a change
    # to it; one sent by mistake cost a 75-minute fit. Refused before anything runs, once per call.
    asked = k1(1e-3, 4e-3, justification="a mistake?")
    assert asked["applied"] is False and asked["error_cause"] == "implicit_base"
    assert asked["error"] == (
        "make_changes: no `base_version`, so this change would apply to the working model, v2, "
        "which is not the best version; v1 is. NOTHING was applied. Send `base_version=1` to "
        "change the best, or this same call again to change v2."
    )
    assert k1(1e-3, 5e-3, justification="another")["error_cause"] == "implicit_base"
    out = k1(1e-3, 5e-3, justification="yes, v2")
    assert out["message"] == "Change applied to v2 and saved as v3; best is v1."
    # A HEAD the agent restored is a base it chose.
    assert _call(mcp, "restore_version", {"version": 0})["version"] == 0
    out = k1(1e-3, 6e-3, justification="on from v0")
    assert out["message"] == "Change applied to v0 and saved as v4; best is v1."


def test_reads_during_a_fit_show_the_last_version_and_say_so(tmp_path, monkeypatch):
    """PEtab-MCP#330: reads take no lock, so beside a fit they saw the change being fitted and the
    last fit at once: `get_fit_summary` charged that change's k beside the last fit's nll, a BIC
    no version has, and `query_data` paired its parameter table with the last fit's records. Each
    read now says which version it shows, and while a fit runs, that one is running."""
    import threading

    from petab_mcp.errors import ModelUpdateError

    mcp = _server(tmp_path, auto_fit=True)
    first = _call(
        mcp, "make_changes", {"antimony": _antimony(), "justification": "v0", "n_starts": 2}
    )
    assert first["committed"] is True, first.get("error")
    settled = _call(mcp, "get_fit_summary", {})
    assert settled["version"] == 0 and "fit_running" not in settled
    assert _call(mcp, "get_model_structure", {})["version"] == 0

    fitting_, release = threading.Event(), threading.Event()

    def _fit(self, n_starts=None):
        fitting_.set()
        release.wait(60)
        raise ModelUpdateError("the stub's fit ended")

    monkeypatch.setattr(PetabSession, "_auto_fit_and_improvement", _fit)
    change = {"antimony": _antimony("r3: A => ; k3 * A;"), "justification": "a loss of A"}
    running = threading.Thread(target=_call, args=(mcp, "make_changes", change))
    running.start()
    try:
        assert fitting_.wait(60)
        summary = _call(mcp, "get_fit_summary", {})
        table = _call(mcp, "query_data", {"sql": "SELECT parameter_id FROM parameters"})
        structure = _call(mcp, "get_model_structure", {})
    finally:
        release.set()
        running.join(60)

    assert summary["version"] == 0 and summary["k"] == settled["k"]
    assert summary["bic"] == settled["bic"]
    assert summary["fit_running"].startswith("a change is being fitted; this read shows v0")
    assert table["version"] == 0 and "fit_running" in table
    assert "k3" not in {row["parameter_id"] for row in table["rows"]}
    assert structure["version"] is None and "k3" in structure["parameters"]
    assert "that change's model, not a version yet" in structure["fit_running"]


def test_a_merge_hint_names_its_rename_and_taking_it_merges_the_pair(tmp_path):
    """PEtab-MCP#283, end to end: `k1*k3` is one rate written as two, so the fit's hints offer the
    tie with the op that makes it. Sent as given, it merges the two in one op: the result says
    which row stayed and warns of no dropped parameter."""
    mcp = _server(tmp_path, auto_fit=True)
    first = _call(
        mcp,
        "make_changes",
        {
            "antimony": _antimony("k3 = 2.0;").replace("k1 * A;", "k1 * k3 * A;"),
            "justification": "a split rate",
            "n_starts": 4,
        },
    )
    assert first["committed"] is True, first["message"]
    (hint,) = [h for h in first["merge_hints"] if set(h["parameters"]) == {"k1", "k3"}]
    old, new = hint["parameters"][1], hint["parameters"][0]
    assert hint["take"] == [{"op": "rename", "old": old, "new": new}]
    res = _call(
        mcp,
        "make_changes",
        {"model_edits": hint["take"], "justification": "one rate", "n_starts": 2},
    )
    assert res["committed"] is True, res["message"]
    texts = [m["message"] for m in res["messages"]]
    assert any(t.startswith(f"rename merged `{old}` into `{new}`") for t in texts), texts
    assert not any("previously-estimated" in t for t in texts), texts


@pytest.mark.parametrize(
    ("edits", "said"),
    [
        ([{"old": "k2", "new": "k1"}], ["model_edits[0]: `op` is missing."]),
        ([{"op": "remove_species", "id": "A"}], ["model_edits[0]: 'remove_species' is no op."]),
        (
            [{"op": "rename", "old": "k2", "new": "k1", "lower_bound": 1e-3}],
            ["`lower_bound` is no field of an edit.", "A parameter's bounds go in `parameters`."],
        ),
        ("garbage", ["`model_edits` is a list of edits"]),
    ],
)
def test_a_malformed_edit_is_refused_naming_what_is_wrong(tmp_path, edits, said):
    """Pydantic's own error, its input echoed and a docs link, answered an edit sent without `op`,
    with an op that does not exist or with a bound in it: crauste, luna raimundez 18, sneyd 28/29,
    pointers_off raimundez 6 (PEtab-MCP#341)."""
    out = _call(_server(tmp_path), "make_changes", {"justification": "x", "model_edits": edits})
    assert out["applied"] is False and out["error_cause"] == "malformed_edit", out
    assert all(s in out["error"] for s in said) and "pydantic" not in out["error"], out["error"]


def test_a_stored_versions_model_text_shows_its_fitted_values(tmp_path):
    """progress_off alkan 18 froze `Kc` at the value the model text showed, the one it was written
    with, taking it for the fitted one (PEtab-MCP#341). A version's table holds its fitted
    values, and `get_model(version=N)` shows them in its source."""
    import pandas as pd

    mcp = _server(tmp_path)
    _call(mcp, "make_changes", {"antimony": _antimony(), "justification": "v0"})
    stored = tmp_path / "prov" / "versions" / "v0" / "parameters.tsv"
    df = pd.read_csv(stored, sep="\t", index_col=0)
    df.loc["k1", "nominalValue"] = 3.214567891
    df.to_csv(stored, sep="\t")
    text = _call(mcp, "get_model", {"version": 0})["result"]
    assert "k1 = 3.214567891;" in text and "k2 = 0.1;" in text
    assert _call(mcp, "get_version", {"version": 0})["model_antimony"] == text


def test_the_working_model_text_shows_its_fitted_values(session):
    """The same for the working model, whose table a fit writes its values into."""
    from petab_mcp import model as model_mod

    session.problem.parameter_df.loc["k1", "nominalValue"] = 3.214567891
    assert re.search(r"\bk1 = 3\.214567891;", model_mod.get_model(session))


def test_an_initial_value_sent_back_at_its_fitted_value_stays_estimated(session):
    """The model text shows the table's values, so an initial value fitted onto 1 reads `= 1`.
    Sent back, the 0/1 convention read that as a re-declaration and held it fixed on the next,
    unrelated edit (PEtab-MCP#341)."""
    from petab_mcp import model as model_mod
    from petab_mcp.parameters import estimated_ids

    extra = ("species C in compartment_;", "C = C_init;", "C_init = 5;", "r3: C => ; k1 * C;")
    O.set_model(session, _antimony(*extra), justification="C decays")
    assert "C_init" in estimated_ids(session.problem.parameter_df)
    session.problem.parameter_df.loc["C_init", "nominalValue"] = 1.0  # where its fit put it
    text = model_mod.get_model(session)
    assert "C_init = 1;" in text
    O.set_model(session, text, justification="the model as shown")
    assert "C_init" in estimated_ids(session.problem.parameter_df)


def test_a_minted_pair_is_tied_by_a_rename_on_the_text_edits_apply_to(tmp_path):
    """`model_edits` apply to the built model (PEtab-MCP#328), which writes a minted
    `<species>_init`, so the hint ties two of them with a `rename` there, and it commits. The hint
    read `session.model_source`, gone with #328, and lost its ops to the caught error."""
    from petab.v2.models.sbml_model import SbmlModel

    from petab_mcp.identifiability import tie_ops

    mcp = _server(tmp_path)
    pools = ("species C in compartment_;", "species D in compartment_;", "C = 2.0;", "D = 3.0;")
    source = _antimony(*pools, "k3 = 0.2;", "r3: C => D; k3 * C;")
    _call(mcp, "make_changes", {"antimony": source, "justification": "pools"})
    text = _text(mcp, "get_model", {})
    ops = tie_ops("C_init", "D_init", text, SbmlModel.from_antimony(text).sbml_model)
    assert ops == [{"op": "rename", "old": "D_init", "new": "C_init"}]
    res = _call(mcp, "make_changes", {"model_edits": ops, "justification": "one size"})
    assert res["committed"] is True, res["message"]
    assert re.search(r"\bD = C_init;", _text(mcp, "get_model", {}))


def test_the_ops_that_tie_two_minted_initial_values_commit(tmp_path):
    """PEtab-MCP#336: boehm agents were offered a `rename` of a minted `<species>_init`, which
    fails ("does not occur in the model") and, written the other way, is refused (the reconcile
    reserves the name). The ops a hint now gives for two minted rows commit, and a tie v0's fit
    does not hint is warned."""
    from petab.v2.models.sbml_model import SbmlModel

    from petab_mcp.identifiability import UNHINTED_TIE, tie_ops

    mcp = _server(tmp_path, auto_fit=True)
    source = _antimony(
        "species C in compartment_;",
        "species D in compartment_;",
        "C = 2.0;",
        "D = 3.0;",
        "k3 = 0.2;",
        "r3: C => D; k3 * C;",
    )
    first = _call(
        mcp, "make_changes", {"antimony": source, "justification": "pools", "n_starts": 1}
    )
    assert first["committed"] is True, first["message"]
    render = SbmlModel.from_antimony(_text(mcp, "get_model", {})).sbml_model
    ops = tie_ops("C_init", "D_init", source, render)
    assert [(op["op"], op["id"]) for op in ops] == [("set_initial", "C"), ("set_initial", "D")]
    res = _call(
        mcp, "make_changes", {"model_edits": ops, "justification": "one size", "n_starts": 1}
    )
    assert res["committed"] is True, res["message"]
    assert re.search(r"\bD = C_init;", _text(mcp, "get_model", {}))
    hinted = {frozenset(h["parameters"]) for h in first.get("merge_hints") or []}
    warned = [m for m in res["messages"] if m["message"].startswith(UNHINTED_TIE)]
    assert bool(warned) == (frozenset({"C_init", "D_init"}) not in hinted), warned


def test_a_chain_reports_what_its_rate_implies_when_a_folded_row_changes(tmp_path):
    """C phosphorylating E and dephosphorylating it again drives `E phosphorylates A` both ways,
    "modulated by C", its folded rate rising with it read as activated; rewriting the folded rows
    alone, the last row as it was, reports the new input."""
    mcp = _statements_server(tmp_path)
    out = _call(mcp, "make_changes", {
        "justification": "x",
        "statements": ["r1: C phosphorylates E at S1", "r2: C dephosphorylates E at S1",
                       "r3: E{pS1} phosphorylates A at S3"],
        "bindings": {"r1+r2+r3": "fold"},
        "mechanisms": [_modulated("k*amount(enz_0)", "k")],
    })
    assert out["applied"] is True, out.get("error")
    said = " ".join(m["message"] for m in out["messages"])
    assert ("`r1+r2+r3`: its rows give `modulated by C`, and its rate never falls as C rises, "
            "so it reads as `activated by C`") in said
    out = _call(mcp, "make_changes", {
        "justification": "x",
        "statement_edits": [{"op": "replace_row", "row": "r1: D phosphorylates E at S1"},
                            {"op": "replace_row", "row": "r2: D dephosphorylates E at S1"}],
    })
    assert out["applied"] is True, out.get("error")
    said = " ".join(m["message"] for m in out["messages"])
    assert "give `modulated by D`, and its rate never falls as D rises" in said


def test_reordered_rows_drop_no_start(tmp_path):
    """The species numbered afresh is named by its form, not by the id another had."""
    mcp = _statements_server(tmp_path)
    rows = ["p: K phosphorylates S at S1", "z: J dephosphorylates S at S1"]
    for order in (rows, rows[::-1]):
        out = _call(mcp, "make_changes", {
            "justification": "x", "statements": [_CONV, *order],
            "bindings": {"conv": "mass_action", "p": "indra_default", "z": "indra_default"}})
        assert out["applied"] is True, out.get("error")
        assert "no longer sets the initial amount" not in " ".join(
            m["message"] for m in out["messages"])


def test_a_chain_folded_into_a_rate_keeps_its_signs(tmp_path):
    """`S inhibits E` folded into `A -> B by E`: a rate falling with S is the chain's "inhibited
    by S", marked on the binding; one rising with it reverses the chain, refused."""
    mcp = _statements_server(tmp_path)

    def make(rate, *parameters, binding="fold"):
        return _call(mcp, "make_changes", {
            "justification": "x",
            "statements": ["r1: S inhibits E", "r2: A -> B by E"],
            "bindings": {"r1+r2": binding},
            "mechanisms": [{"statement_type": "Inhibition+Conversion", "policy": "fold",
                            "scheme": f"obj_from() >> obj_to() @ {rate}",
                            "parameters": list(parameters)}],
        })

    # Bound to a shared constant or not.
    for binding in ("fold", "fold k=k_on"):
        out = make("k*amount(subj_0)", "k", binding=binding)
        assert out["applied"] is False and out["error_cause"] == "malformed_mechanism"
        assert ("binding 'r1+r2': its rows support only `inhibited by S`: by all of them, S lowers "
                "the reaction, but its rate never falls as S rises") in out["error"]
    out = make("k/(1 + amount(subj_0)/K)", "k", "K")
    assert out["applied"] is True, out.get("error")
    assert "Row `r2` names no state of E" not in " ".join(m["message"] for m in out["messages"])
    assert ("binding r1+r2: fold; inhibited by S"
            in _text(mcp, "get_model", {"format": "statements"}))
    assert "Inhibition+Conversion: fold(K, k) (written this run)" in _text(mcp, "list_mechanisms", {})
    assert _text(mcp, "list_mechanisms", {"statement_types": ["Inhibition+Conversion"]}) == (
        "Inhibition+Conversion | fold (written this run) | parameters: K, k\n"
        "  obj_from() >> obj_to() @ k/(1 + amount(subj_0)/K)"
    )
