from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from petab_mcp import operations as O
from petab_mcp import parameters as P
from petab_mcp.errors import PetabMcpError
from petab_mcp.operations import OperationError
from petab_mcp.references import StubReferenceResolver
from petab_mcp.session import PetabSession

from conftest import solve_sigma

# The shipped toy model (tests/data/toy_v2/model.ant), used as the base for every re-author.
# Structural edits are made by authoring this base with the change applied via ``set_model`` —
# ``{extra}`` is where extra reaction lines are spliced in.
_BASE_MODEL = """model conversion_reaction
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


def _set_model(session, extra=(), *, justification="test", **kwargs):
    """Re-author the base model with ``extra`` reaction lines spliced in (each on its own line)."""
    antimony = _BASE_MODEL.format(extra="".join(f"  {line}\n" for line in extra))
    return O.set_model(session, antimony, justification=justification, **kwargs)


def _ids(session):
    return {r["parameterId"] for r in P.parameters_to_records(session.problem)}


def _species(session):
    sm = session.model.sbml_model
    return {sm.getSpecies(i).getId() for i in range(sm.getNumSpecies())}


# -- enforcement -----------------------------------------------------------
def test_requires_justification(session):
    with pytest.raises(OperationError):
        O.set_model(
            session, _BASE_MODEL.format(extra=""), justification="  ", references=["PMID:1"]
        )


def test_commit_change_refuses_a_no_op_edit(session):
    """`_commit_change` with no callback must raise, not record an empty edit.

    Neither real caller can reach this (set_model always passes model_build, change_parameters
    always passes param_edit), so the guard is unreachable today and was briefly removed as dead
    code. It is not: without it, both callbacks None falls straight through to the recording
    step, applying nothing but still appending an `edit` event to the append-only provenance log
    step, applying nothing but still appending an `edit` event to the append-only provenance log.
    A no-op entry in an audit trail is worse than a crash, so the contract the docstring states is
    enforced, and the log must stay untouched.
    """
    before_events = len(session.provenance.recent_events(limit=1000))
    before_version = session.provenance.current_version

    with pytest.raises(ValueError, match="at least one callback"):
        O._commit_change(session, "bogus_op", {}, "a justification", None)

    assert len(session.provenance.recent_events(limit=1000)) == before_events
    assert session.provenance.current_version == before_version


def test_references_optional_for_model_ops(session):
    # references are optional for model ops now (justification still required).
    res = _set_model(session, ["J: B => D; k3 * B;"], justification="B is degraded to D")
    assert res["applied"] is True
    assert res["references"] == []


def test_no_parsimony_warning_when_reusing_species(session):
    # a repair reusing existing species introduces no new species -> no parsimony warning
    # (a sigma-bound-tightening warning may still appear; that's a separate concern)
    res = _set_model(session, ["J: A => B; k3 * A;"], justification="extra forward conversion")
    assert res["applied"] is True
    assert not any("unobserved species" in w for w in res["warnings"])


def test_no_parsimony_warning_when_new_species_feeds_observable(session):
    # C is unobserved but PRODUCES the observed species B (C -> B), so the data constrains it
    # through the network — a legitimate upstream addition, not a degenerate sink. The warning
    # must not fire, or it trains the agent to ignore the one warning type that ever does.
    res = _set_model(session, ["J: C => B; k3 * C;"], justification="C is converted to B")
    assert res["applied"] is True
    assert "C" in _species(session)
    assert not any("unobserved species" in w for w in res["warnings"])


def test_no_parsimony_warning_for_a_parameter_free_sink(session):
    # D is a pure downstream sink of the observed species B (B -> D), starting empty: read by
    # nothing and carrying no parameter, it fits as `B ->` does (bruno, PEtab-MCP#341).
    res = _set_model(session, ["J: B => D; k3 * B;"], justification="B drains to D")
    assert res["applied"] is True
    assert not any("unobserved species" in w for w in res["warnings"])


@pytest.mark.parametrize(
    "own", [["K: D => ; k4 * D;"], ["D = D_init;", "D_init = 0.5;"]], ids=["decay", "initial"]
)
def test_parsimony_warning_fires_for_a_sink_with_a_parameter_of_its_own(session, own):
    # D's own decay rate, or its estimated initial value, is a parameter no data constrains.
    res = _set_model(session, ["J: B => D; k3 * B;", *own], justification="B drains to D")
    assert res["applied"] is True
    assert any("unobserved species ['D']" in w for w in res["warnings"])


def test_the_placeholder_species_is_neither_warned_about_nor_counted(session):
    # A closed-form model (a rule, no species) gets the server's placeholder species, which no
    # warning, structure or count names (PEtab-MCP#331).
    from petab_mcp import reconcile as R
    from petab_mcp.model import model_structure

    res = O.set_model(session, "model m\n  k1 = 0.5;\n  B := k1;\nend\n", justification="closed")
    assert res["applied"] is True
    assert _species(session) == {R.PLACEHOLDER_SPECIES}
    assert not any(R.PLACEHOLDER_SPECIES in w for w in res["warnings"])
    structure = model_structure(session, initial_conditions="")
    assert structure["species"] == [] and structure["initial_conditions"] == []
    assert session.describe()["n_species"] == 0
    # Copied back into a model with real species, it is pruned without a word.
    res = _set_model(session, [f"species {R.PLACEHOLDER_SPECIES} in compartment_;"])
    assert R.PLACEHOLDER_SPECIES not in _species(session)
    assert not any(R.PLACEHOLDER_SPECIES in w for w in res["warnings"])


def _blinded_session(tmp_path):
    """The toy problem, blinded: its observable reads ``readout_B``, a measurement mapping the
    model must define by an assignment rule."""
    work = tmp_path / "blinded"
    shutil.copytree(Path(__file__).parent / "data" / "toy_v1", work)
    observables = work / "observables.tsv"
    observables.write_text(observables.read_text().replace("\tB\t", "\treadout_B\t"))
    return PetabSession(
        str(work / "problem.yaml"),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
    )


def test_a_readout_rule_carries_what_it_reads_into_the_observed_set(tmp_path):
    # On a blinded problem the formula names only `readout_B`, never a species. Read off the
    # formula alone, every added species was reported as feeding no observable — all ten, in one
    # model. C feeds B, which the readout reads; the sink D, with a decay of its own, is flagged.
    session = _blinded_session(tmp_path)
    res = _set_model(session, ["readout_B := B;", "J: C => B; k3 * C;"], justification="C feeds B")
    assert res["applied"] is True
    assert not any("unobserved species" in w for w in res["warnings"])
    res = _set_model(
        session,
        ["readout_B := B;", "J: B => D; k3 * B;", "K: D => ; k4 * D;"],
        justification="B to D",
    )
    assert any("unobserved species ['D']" in w for w in res["warnings"])


# -- re-author: reconcile of new/removed structure -------------------------
def test_reauthor_auto_adds_species_and_params(session):
    res = _set_model(
        session, ["J: B => D; k3 * B;"], justification="B converts to D", references=["PMID:1"]
    )
    assert res["applied"] is True
    assert "D" in _species(session)
    # D is created EMPTY (no declared initial), so it gets NO `D_init` — an unset initial is an
    # empty pool, and minting a zero-nominal parameter for it is the artifact the IC convention
    # removes. Only the rate constant is added.
    assert "k3" in _ids(session)
    assert "D_init" not in _ids(session)
    assert set(res["reconcile"]["parameters"]["added"]) == {"k3"}


def test_empty_pool_ic_is_not_parametrised(session):
    # A species created EMPTY (t0 == 0, whether written as `D = 0;` or left unwritten) gets NO
    # `<sid>_init` at all. It used to get one FIXED at 0: a row nothing could ever use (the draft
    # TSV carries only bounds/scale, and `parameters=` sets bounds/scale), which regenerated into
    # the draft on every commit and, being zero-nominal, could not live on log10. ICs are
    # otherwise ESTIMATED by default.
    _set_model(session, ["J: B => D; k3 * B;"], justification="B converts to D")
    assert "D_init" not in session.problem.parameter_df.index
    assert session.model.sbml_model.getParameter("D_init") is None


def test_seeded_ic_estimated_by_default(session):
    # A newly-authored species given a positive initial is ESTIMATED (always-on): the declared
    # value is only a guess and must never be silently frozen (issue #90).
    _set_model(
        session,
        ["J: B => D; k3 * B;", "D = 5.0;"],
        justification="B converts to D, D seeded at a guess",
    )
    row = session.problem.parameter_df.loc["D_init"]
    assert int(row["estimate"]) == 1
    assert abs(float(row["nominalValue"]) - 5.0) < 1e-9


def test_reauthor_change_rate_law(session):
    # Re-authoring the same reaction id with a new rate law replaces its kinetic law.
    _set_model(session, ["J: B => D; k3 * B;"], justification="x", references=["PMID:1"])
    res = _set_model(
        session, ["J: B => D; k3 * B * B;"], justification="second order", references=["PMID:2"]
    )
    assert res["applied"] is True
    rxn = session.model.sbml_model.getReaction("J")
    formula = rxn.getKineticLaw().getFormula()
    assert "B * B" in formula.replace("^", " ") or "B^2" in formula


def test_reauthor_without_reaction_prunes_orphans(session):
    # Author a reaction that introduces D, then re-author WITHOUT it: D and its params are pruned.
    _set_model(session, ["J: B => D; k3 * B;"], justification="x", references=["PMID:1"])
    res = _set_model(session, [], justification="retract the sink", references=["PMID:3"])
    assert res["applied"] is True
    assert "D" not in _species(session)
    assert not ({"D_init", "k3"} & _ids(session))  # orphans pruned from the table


# -- parameter operations --------------------------------------------------
# -- initial-condition report (issue #57) ----------------------------------
def test_commit_result_includes_initial_conditions(session):
    # Every reconciling model op reports each species' IC status; a new species is flagged.
    res = _set_model(session, ["J: B => D; k3 * B;"], justification="B converts to D")
    ics = {r["species"]: r for r in res["initial_conditions"]}
    assert {"A", "B", "D"} <= set(ics)
    # D is an empty pool carried as a literal: no IC parameter, so nothing was "added" for it,
    # but the declared t=0 still governs the simulated state and must be reported as such.
    assert ics["D"]["ic_parameter"] is None and ics["D"]["newly_added"] is False
    assert ics["D"]["declared_t0"] == 0.0
    assert ics["D"]["t0_source"] == "fixed" and ics["D"]["declared_t0_used"] is True
    assert "costs nothing in k" in ics["D"]["note"]


def test_no_parameter_estimate_or_fix_operation():
    # Changing a parameter's estimate status in-loop is deliberately unsupported — no such op.
    assert not hasattr(O, "estimate_parameter")
    assert not hasattr(O, "change_parameter_estimated")
    assert not hasattr(O, "fix_parameter")


def test_change_parameters_scale(session):
    res = O.change_parameters(
        session, [{"parameter_id": "sigma_B", "scale": "log10"}], justification="spans magnitudes"
    )
    assert res["applied"] is True
    assert res["operation"] == "make_changes"
    assert res["references"] == []  # references optional for parameter operations
    recs = {r["parameterId"]: r for r in P.parameters_to_records(session.problem)}
    assert recs["sigma_B"]["parameterScale"] == "log10"


def test_change_parameters_requires_justification(session):
    with pytest.raises(OperationError):
        O.change_parameters(
            session, [{"parameter_id": "sigma_B", "scale": "log10"}], justification=""
        )


def test_change_parameters_with_no_entry_is_a_refit_that_changes_nothing(session):
    """`make_changes(n_starts=...)` alone refits the working model: an edit of no bound."""
    before = P.parameters_to_records(session.problem)
    assert O.change_parameters(session, [], justification="more starts")["applied"] is True
    assert P.parameters_to_records(session.problem) == before


def test_change_parameters_invalid_scale_is_reverted(session):
    # A_init has lowerBound 0 -> log10 is invalid; the table must be unchanged.
    before = {r["parameterId"]: r for r in P.parameters_to_records(session.problem)}
    with pytest.raises(OperationError):
        O.change_parameters(
            session, [{"parameter_id": "A_init", "scale": "log10"}], justification="x"
        )
    after = {r["parameterId"]: r for r in P.parameters_to_records(session.problem)}
    assert after["A_init"] == before["A_init"]


def test_a_bound_alone_is_checked_against_the_rows_log_scale(session):
    """#285: fontaine 96 sent `lower_bound: 0` without a scale on a log10 parameter. The bound was
    stored, and the fit died in pyPESTO's start sampling on numpy's uniform(-inf, ...) overflow,
    read as an ill-posed ODE; three attempts later the agent dropped the structure."""
    from petab.v2.C import LOWER_BOUND

    refused = r"log10 scale for 'k1': lowerBound=0.0 .*`scale: lin`"
    with pytest.raises(OperationError, match=refused):
        O.change_parameters(
            session,
            [{"parameter_id": "k1", "lower_bound": 0.0, "upper_bound": 10.0}],
            justification="x",
        )
    assert float(session.problem.parameter_df.loc["k1", LOWER_BOUND]) > 0  # reverted
    linear = [{"parameter_id": "k1", "lower_bound": 0.0, "upper_bound": 10.0, "scale": "lin"}]
    assert O.change_parameters(session, linear, justification="x")["applied"] is True


def test_change_parameters_bounds(session):
    res = O.change_parameters(
        session,
        [{"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3}],
        justification="physiological range",
    )
    assert res["applied"] is True
    recs = {r["parameterId"]: r for r in P.parameters_to_records(session.problem)}
    assert float(recs["k1"]["lowerBound"]) == 1e-3
    assert float(recs["k1"]["upperBound"]) == 1e3


def test_a_one_bound_edit_keeps_the_other_bound(session):
    """A one-sided edit was refused 21x in 21 runs of one sweep (#284), and its meaning is plain:
    the bound it leaves out stays as it is. The result says which box that makes."""
    res = O.change_parameters(
        session, [{"parameter_id": "k1", "lower_bound": 1e-3}], justification="one side"
    )
    assert res["applied"] is True
    said = "'k1': only its lower bound was sent, so the box is [0.001, 100]."
    assert said in [m["message"] for m in res["messages"]]
    recs = {r["parameterId"]: r for r in P.parameters_to_records(session.problem)}
    assert (float(recs["k1"]["lowerBound"]), float(recs["k1"]["upperBound"])) == (1e-3, 100.0)


def test_a_one_bound_edit_past_the_kept_bound_names_the_bound_to_send(session):
    """The table's own refusal of an empty box speaks of a zero-width pin, which is not what a
    lower bound above the kept upper one is."""
    before = P.parameters_to_records(session.problem)
    with pytest.raises(OperationError, match=r"\[1000, 100\].*upper bound stays.*upper_bound"):
        O.change_parameters(
            session, [{"parameter_id": "k1", "lower_bound": 1e3}], justification="one side"
        )
    assert P.parameters_to_records(session.problem) == before


def test_a_forks_one_bound_edit_keeps_the_forked_versions_other_bound(session):
    """A `base_version` fork restores that version's box, so the bound left out is that one, not
    the abandoned branch's."""
    stored = session.problem.parameter_df.copy()
    stored.loc["k1", "lowerBound"] = 1e-2  # the forked version's box; HEAD's lower is 1e-4
    res = _set_model(
        session,
        justification="fork",
        parameters=[{"parameter_id": "k1", "upper_bound": 5.0}],
        restore_parameter_df=stored,
    )
    recs = {r["parameterId"]: r for r in P.parameters_to_records(session.problem)}
    assert (float(recs["k1"]["lowerBound"]), float(recs["k1"]["upperBound"])) == (1e-2, 5.0)
    said = "'k1': only its upper bound was sent, so the box is [0.01, 5]."
    assert said in [m["message"] for m in res["messages"]]


def test_change_parameters_names_an_assignment_rule_symbol(session):
    """An analyst bounding `d16_kf_pinned`, a statements binding's rule, got the generic unknown-id
    text on the edit path while get_parameters explained it (#86)."""
    _set_model(session, ["r3: A => ; k3_bound * A;", "k3_bound := 2 * k1;"])
    with pytest.raises(PetabMcpError, match=r"assignment rule of the model.*it reads k1\."):
        O.change_parameters(
            session,
            [{"parameter_id": "k3_bound", "lower_bound": 1e-3, "upper_bound": 1.0}],
            justification="x",
        )


def test_change_parameters_names_a_noise_placeholder(session):
    """`noiseParameter1_<obs>` got "Unknown parameter id ... Known ids: [...]" (17x, #86), and the
    agent kept trying to estimate a value the measurement table sets."""
    odf = session.problem.observable_df.copy()
    odf["noiseFormula"] = "noiseParameter1_obs_B"
    odf["noisePlaceholders"] = "noiseParameter1_obs_B"
    session.problem = session.problem.replace(observable_df=odf)
    with pytest.raises(
        PetabMcpError, match="noise placeholder of observable 'obs_B'.*noiseParameters"
    ):
        O.change_parameters(
            session,
            [{"parameter_id": "noiseParameter1_obs_B", "lower_bound": 1e-3, "upper_bound": 1.0}],
            justification="estimate the noise",
        )


def test_a_bound_on_an_inner_solved_sigma_is_refused(session):
    """#267: the fit solves an estimated noise sigma analytically on [0, inf), whatever its table
    says, so a bound on one was stored and ignored: fontaine 8 v29 bounded one at 9.0 and got 11.96
    back, reported "at upper bound". Refused, and the batch with it; a FIXED sigma, which the fit
    never solves, still takes bounds (test_the_seed_survives_a_parameters_only_edit)."""
    solve_sigma(session)
    with pytest.raises(OperationError, match="'sigma_B'.*solves this noise sigma") as exc:
        O.change_parameters(
            session,
            [
                {"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3},
                {"parameter_id": "sigma_B", "lower_bound": 1e-3, "upper_bound": 9.0},
            ],
            justification="cap the noise",
        )
    assert exc.value.cause == "inner_solved_bound"
    assert session.problem.parameter_df.loc[["k1", "sigma_B"], "upperBound"].tolist() == [100, 100]


def test_a_bound_on_a_sigma_the_noise_formula_names_applies(session):
    """The outer search fits such a sigma, within its box: its bounds were refused as those of one
    the fit solves analytically, and its pins were not listed."""
    from petab_mcp import fitting

    session.problem.parameter_df.loc["sigma_B", "estimate"] = True
    bounds = {"parameter_id": "sigma_B", "lower_bound": 1e-3, "upper_bound": 9.0}
    res = O.change_parameters(session, [bounds], justification="cap the noise")
    assert res["applied"] is True
    p = session.problem
    (pin,) = fitting.parameters_at_bound({"sigma_B": 9.0}, p.parameter_df, problem=p)
    assert (pin["parameter_id"], pin["bound_value"]) == ("sigma_B", 9.0)


def test_a_bound_applies_without_measurements(session):
    """A measurement table with only its header loads as none."""
    session.problem = session.problem.replace(measurement_df=None)
    bounds = {"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 9.0}
    assert O.change_parameters(session, [bounds], justification="narrow k1")["applied"] is True


def test_no_pin_where_the_bound_cannot_be_widened(session):
    """#341: the fit report listed an inner-solved sigma at its bound, whose bounds are refused
    above (isensee 63612603_69), and a value at a linear lower bound of 0, where its term is off
    (lucarelli 63782292_0/3; 0.9 of [0, 100] was within the 1% too). The same pins on a log10 or an
    upper bound are still listed, and without the problem the sigma is too."""
    from petab_mcp import fitting

    df = solve_sigma(session).parameter_df
    fitted = {"A_init": 0.9, "B_init": 100.0, "sigma_B": 1e-4, "k1": 1e-4}
    pins = fitting.parameters_at_bound(fitted, df, problem=session.problem)
    assert [(p["parameter_id"], p["side"]) for p in pins] == [("B_init", "upper"), ("k1", "lower")]
    assert "sigma_B" in {p["parameter_id"] for p in fitting.parameters_at_bound(fitted, df)}


def test_change_parameters_batch_applies_bounds_and_scale_atomically(session):
    # One call retunes several parameters at once — the point of the batched editor.
    res = O.change_parameters(
        session,
        [
            {"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3},
            {"parameter_id": "sigma_B", "scale": "log10"},
        ],
        justification="coherent retuning",
    )
    assert res["applied"] is True
    recs = {r["parameterId"]: r for r in P.parameters_to_records(session.problem)}
    assert float(recs["k1"]["lowerBound"]) == 1e-3 and float(recs["k1"]["upperBound"]) == 1e3
    assert recs["sigma_B"]["parameterScale"] == "log10"


def test_change_parameters_single_entry_bounds_and_scale(session):
    # ONE entry carrying BOTH a bound change and a scale change (the merged-entry path that
    # a `changes_by_id` payload produces): bounds must apply AND the positive-box check must run
    # against the new scale+bounds. k1 = 0.5 with lb 1e-3 is a valid log10 box.
    res = O.change_parameters(
        session,
        [
            {"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3, "scale": "log10"},
        ],
        justification="retune k1 box and scale together",
    )
    assert res["applied"] is True
    recs = {r["parameterId"]: r for r in P.parameters_to_records(session.problem)}
    assert float(recs["k1"]["lowerBound"]) == 1e-3 and float(recs["k1"]["upperBound"]) == 1e3
    assert recs["k1"]["parameterScale"] == "log10"


def test_change_parameters_rejects_unknown_entry_key(session):
    # A misspelled optional key must be REJECTED, not silently dropped (a `scal` typo would
    # otherwise leave the scale unchanged while the call reports success).
    with pytest.raises(OperationError, match="unknown key"):
        O.change_parameters(
            session,
            [{"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3, "scal": "log10"}],
            justification="typo'd scale key",
        )


def test_change_parameters_duplicate_id_rejected(session):
    with pytest.raises(OperationError, match="more than one entry"):
        O.change_parameters(
            session,
            [
                {"parameter_id": "k1", "scale": "log10"},
                {"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3},
            ],
            justification="combine these",
        )


def test_change_parameters_bad_range_reverts(session):
    with pytest.raises(Exception):
        O.change_parameters(
            session,
            [{"parameter_id": "k1", "lower_bound": 10.0, "upper_bound": 1.0}],
            justification="x",
        )
    recs = {r["parameterId"]: r for r in P.parameters_to_records(session.problem)}
    assert float(recs["k1"]["upperBound"]) != 1.0  # not applied


# -- repeated-widening backstop (issues #56, #269) --------------------------
def _add_version(session, *, upper, nllh, structure="s0", parent=None):
    """Snapshot a real version whose stored parameter table sets k1's UPPER bound to ``upper``,
    whose meta records ``structure_hash`` ``structure`` and ``neg_log_likelihood`` ``nllh``
    (``None`` => none recorded), descending from ``parent`` (default HEAD). The guard walks these
    stored tables and metas along ``parent``, so this mirrors how a real fit lands on disk."""
    from petab.v2.C import UPPER_BOUND

    df = session.problem.parameter_df.copy(deep=True)
    df.loc["k1", UPPER_BOUND] = upper
    meta = {"structure_hash": structure}
    if nllh is not None:
        meta["neg_log_likelihood"] = nllh
    return session.provenance.snapshot_version(
        session.problem.model.to_antimony(), df, kind="fit", parent=parent, meta=meta
    )


def _two_negligible_widenings(session, parent=None):
    """A base version and two bounds-only widenings of k1 (100 -> 1e3 -> 1e4), each for
    ΔBIC = 0.1. Returns the last version."""
    base = _add_version(session, upper=100.0, nllh=100.0, parent=parent)
    _add_version(session, upper=1e3, nllh=99.95, parent=base)
    return _add_version(session, upper=1e4, nllh=99.9)


def _pin_k1_at_upper(session, upper):
    """Point the live table + last fit at ``upper`` so k1 reads as re-pinned at its upper bound."""
    from petab.v2.C import UPPER_BOUND

    session.problem.parameter_df.loc["k1", UPPER_BOUND] = upper
    session.simulation = {"fitted_parameters": {"k1": float(upper)}}


def test_reject_third_widening_of_repinning_parameter(session):
    # Two prior bounds-only widenings, still pinned, negligible last gain -> the third widening
    # is refused, and the message counts it as the 3rd, not the "3th" of #269.
    _two_negligible_widenings(session)
    _pin_k1_at_upper(session, 1e4)
    with pytest.raises(OperationError, match="Refusing to widen 'k1' a 3rd time"):
        O._reject_repeated_widening(session, session.problem, "k1", 1e-4, 1e5)


_ROLES = [
    "r3: A => B; V * A / (Km + A);",
    "r4: B => A; kr * B^n / (K2^n + B^n);",
]


@pytest.mark.parametrize(
    "pid,side,advice",
    [
        ("n", "upper", "step function"),
        ("n", "lower", "no cooperativity"),
        ("Km", "upper", "linear form"),
        ("Km", "lower", "constant flux"),
        ("K2", "lower", "constant flux"),
        ("V", "lower", "REMOVE"),
        ("V", "upper", "LEAVE 'V' pinned."),
        ("sigma_B", "lower", "LEAVE 'sigma_B' pinned."),
    ],
)
def test_the_widening_refusal_advises_by_the_parameters_role(session, pid, side, advice):
    """#285: the refusal recommended the LIMITING form for every parameter. For a Hill exponent
    that is a step function (fiedler 34 v12: 79/100 starts NOT_FINITE), for a Michaelis constant
    toward 0 a constant flux (fiedler 31 v6 drove a state negative, 91/100 died). Only a limit the
    solver can integrate is recommended; the others say to leave the parameter pinned."""
    _set_model(session, _ROLES)
    text = O._pinned_limit_advice(session.problem, pid, side)
    assert advice in text
    assert ("do not write it" in text) is (advice in ("step function", "constant flux"))


def test_an_exponent_widened_past_ten_is_warned():
    """#285: alkan 72 widened `n_p21` to 32 and alkan 73 `hrep` to 100."""
    from types import SimpleNamespace

    import pandas as pd
    from petab.v2.models.sbml_model import SbmlModel

    model = SbmlModel.from_antimony(
        "model m\n species A, B; A = 1; B = 0; kr = 1; n = 2; K = 1;\n"
        " r1: A => B; kr * A^n / (K^n + A^n);\nend\n"
    )
    table = pd.DataFrame({"upperBound": [8.0, 100.0]}, index=["n", "K"])
    problem = SimpleNamespace(model=model, parameter_df=table)
    assert "step function" in O._warn_exponent_widening(problem, "n", 32.0)
    assert O._warn_exponent_widening(problem, "n", 10.0) is None
    assert O._warn_exponent_widening(problem, "K", 1e3) is None  # not an exponent


_POWER = ["species C in compartment_;", "C = 0;", "r3: B => C; k1*B;", "r4: C => ; k3*C^h;"]


def test_an_exponent_of_a_base_that_starts_at_0_is_held_at_or_above_1(session):
    """PEtab-MCP#382: below 1, `C^h` has no finite slope where C is 0, so the box below 1 holds no
    fit. Fujita's h_fb, bounded [0.5, 6] by its agent, left 147 of 148 warm starts at 1, their
    gradient pointing below it, where every step failed. The edit raises the bound, and a start
    value below it, and says so; a box wholly below 1 is refused."""
    from petab.v2.C import LOWER_BOUND, NOMINAL_VALUE

    from petab_mcp.errors import ValidationError

    bounds = {"parameter_id": "h", "lower_bound": 0.5, "upper_bound": 6.0, "scale": "lin"}
    result = _set_model(session, _POWER, parameters=[bounds])
    assert float(session.problem.parameter_df.loc["h", LOWER_BOUND]) == 1.0
    assert _said(result, "`h`'s lower bound") == [
        "`h`'s lower bound is raised from 0.5 to 1: reaction `r4` raises `C`, which starts at 0, "
        "to `h`, and below 1 that power's slope at 0 is infinite, so the model cannot be "
        "simulated there."
    ]
    # a minted exponent's box starts at 1...
    power = [*_POWER[:3], "r4: C => ; k3*C^n;"]
    assert _said(_set_model(session, [*power, "n = 2;"]), "`n`'s lower bound") == []
    # ...unless its start value is below 1, which widens the box to it: both are raised
    power = [*_POWER[:3], "r4: C => ; k3*C^m;"]
    result = _set_model(session, [*power, "m = 0.5;"])
    assert float(session.problem.parameter_df.loc["m", NOMINAL_VALUE]) == 1.0
    assert _said(result, "`m`'s lower bound is raised from 0.5 to 1")
    with pytest.raises(ValidationError, match=r"`h`'s bounds \[0.3, 0.9\] lie below 1"):
        _set_model(session, _POWER, parameters=[{**bounds, "lower_bound": 0.3, "upper_bound": 0.9}])


def test_third_widening_rejected_through_full_operation_and_reverts(session):
    # Same, but through the public op: it must raise without applying the new bound.
    from petab.v2.C import UPPER_BOUND

    _two_negligible_widenings(session)
    _pin_k1_at_upper(session, 1e4)
    with pytest.raises(OperationError):
        O.change_parameters(
            session,
            [{"parameter_id": "k1", "lower_bound": 1e-4, "upper_bound": 1e5}],
            justification="widen again",
        )
    assert float(session.problem.parameter_df.loc["k1", UPPER_BOUND]) == 1e4  # unchanged


def test_second_widening_is_allowed(session):
    # Only one prior widening -> the next one is fine (widen at most once is skill guidance;
    # the hard backstop only blocks the THIRD).
    _add_version(session, upper=100.0, nllh=100.0)
    _add_version(session, upper=1e3, nllh=99.95)
    _pin_k1_at_upper(session, 1e3)
    O._reject_repeated_widening(session, session.problem, "k1", 1e-4, 1e5)  # no raise


def test_widening_allowed_when_not_at_bound(session):
    # Two prior widenings but the parameter now sits mid-range -> not the pathology; allowed.
    _two_negligible_widenings(session)
    session.problem.parameter_df.loc["k1", "upperBound"] = 1e4
    session.simulation = {"fitted_parameters": {"k1": 1.0}}  # comfortably inside the box
    O._reject_repeated_widening(session, session.problem, "k1", 1e-4, 1e5)  # no raise


def test_widening_allowed_when_last_gain_is_meaningful(session):
    # The last widening bought a real BIC improvement (ΔBIC = 2*(99.95-80) ≈ 40) -> keep going.
    _add_version(session, upper=100.0, nllh=100.0)
    _add_version(session, upper=1e3, nllh=99.95)
    _add_version(session, upper=1e4, nllh=80.0)
    _pin_k1_at_upper(session, 1e4)
    O._reject_repeated_widening(session, session.problem, "k1", 1e-4, 1e5)  # no raise


def test_widening_allowed_when_last_gain_unknown(session):
    # A version with no neg_log_likelihood before the last widening leaves its BIC gain
    # undeterminable. The backstop is defined by a NEGLIGIBLE gain, so an unknown gain must NOT
    # trigger it.
    _add_version(session, upper=100.0, nllh=100.0)
    _add_version(session, upper=1e3, nllh=None)
    _add_version(session, upper=1e4, nllh=99.9)
    _pin_k1_at_upper(session, 1e4)
    O._reject_repeated_widening(session, session.problem, "k1", 1e-4, 1e5)  # no raise


def test_a_widening_that_lost_bic_is_not_a_negligible_gain(session):
    # #269: the last widening LOST ~710 BIC; it was refused "for a negligible ~-7.1e+02 BIC gain".
    _add_version(session, upper=100.0, nllh=100.0)
    _add_version(session, upper=1e3, nllh=99.95)
    _add_version(session, upper=1e4, nllh=455.0)
    _pin_k1_at_upper(session, 1e4)
    assert O._widening_history(session, "k1", "upper") == (2, pytest.approx(-710.1))
    O._reject_repeated_widening(session, session.problem, "k1", 1e-4, 1e5)  # no raise


def test_a_widening_made_with_a_structural_edit_is_not_counted(session):
    # #269: a step that widened k1 AND changed the structure was counted, and its fit change
    # (here ΔBIC = 0.1) taken as the widening's gain. Only the two bounds-only steps count, and
    # the gain is the last of THOSE (ΔBIC ≈ 19.9), so the next widening is allowed.
    _add_version(session, upper=100.0, nllh=100.0)
    _add_version(session, upper=1e3, nllh=99.95)
    _add_version(session, upper=1e4, nllh=90.0)
    _add_version(session, upper=1e5, nllh=89.95, structure="s1")
    _pin_k1_at_upper(session, 1e5)
    assert O._widening_history(session, "k1", "upper") == (2, pytest.approx(19.9))
    O._reject_repeated_widening(session, session.problem, "k1", 1e-4, 1e6)  # no raise


def test_narrowing_a_repinning_parameter_is_never_blocked(session):
    # Moving the pinned bound INWARD is not a widening -> never guarded.
    _two_negligible_widenings(session)
    _pin_k1_at_upper(session, 1e4)
    O._reject_repeated_widening(session, session.problem, "k1", 1e-4, 5e3)  # no raise


def test_narrowing_resets_widening_count(session):
    # Two widenings then a step that restores the smaller box (an inward move) -> the run of
    # widenings resets, so the next widening is a fresh first, not a blocked third.
    _two_negligible_widenings(session)
    _add_version(session, upper=1e3, nllh=99.95)
    _pin_k1_at_upper(session, 1e3)
    assert O._widening_history(session, "k1", "upper") == (0, None)
    O._reject_repeated_widening(session, session.problem, "k1", 1e-4, 1e4)  # no raise


def test_a_fork_does_not_inherit_the_abandoned_branchs_widenings(session):
    # #269: the history walked version NUMBERS, so a `base_version` fork was charged with the
    # widenings of the branch it left. Forking from the base sees only the base's lineage.
    base = _two_negligible_widenings(session) - 2
    _pin_k1_at_upper(session, 1e4)
    session.derived_from = base
    assert O._widening_history(session, "k1", "upper") == (0, None)
    O._reject_repeated_widening(session, session.problem, "k1", 1e-4, 1e5)  # no raise


def test_widenings_are_counted_along_parents_not_version_numbers(session):
    # The reverse of the fork case: v0 -> v1 -> v2 is abandoned, and v3 -> v4 descend from v0.
    # In number order v2 -> v3 reads as a narrowing that resets the run; along parents, v4 is the
    # second negligible widening since v0, so the third is refused.
    base = _two_negligible_widenings(session) - 2
    fork = _add_version(session, upper=1e3, nllh=99.95, parent=base)
    _add_version(session, upper=1e4, nllh=99.9, parent=fork)
    _pin_k1_at_upper(session, 1e4)
    assert O._widening_history(session, "k1", "upper") == (2, pytest.approx(0.1))
    with pytest.raises(OperationError, match="Refusing to widen"):
        O._reject_repeated_widening(session, session.problem, "k1", 1e-4, 1e5)


@pytest.mark.parametrize(
    ("n", "word"),
    [(1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"), (11, "11th"), (12, "12th"), (13, "13th")]
    + [(21, "21st"), (22, "22nd"), (111, "111th")],
)
def test_ordinal(n, word):
    # #269: the refusal said "a 3th time".
    assert O._ordinal(n) == word


def test_compile_fit_failure_message_reserved_name():
    # A codegen clash on an AMICI-reserved symbol (KeyError 'amici_h') must yield a rename
    # hint that names the offending symbol — NOT the generic "ill-posed ODE" message.
    msg = O._compile_fit_failure_message(KeyError("amici_h"))
    assert "'h'" in msg and "reserves" in msg and "rename" in msg.lower()
    assert "ill-posed" not in msg


def test_compile_fit_failure_message_generic_is_ill_posed():
    # A genuine solver failure keeps the ill-posed guidance.
    msg = O._compile_fit_failure_message(RuntimeError("CVODES failed: too much accuracy"))
    assert "ill-posed" in msg


def test_compile_fit_failure_message_names_the_construct_amici_does_not_support():
    """#285: AMICI's importer refusal ("features that are currently not supported") got the
    ill-posed text, and armistead 21 changed three unrelated things in response. The construct
    sits in the exception the refusal wraps, which a caller may wrap again."""
    construct = "Root-finding for models without differential states is currently not supported."
    try:
        try:
            raise NotImplementedError(construct)
        except NotImplementedError as e:
            raise RuntimeError(
                "The SBML model contains features that are currently not supported by the AMICI "
                "SBML importer."
            ) from e
    except RuntimeError as exc:
        refusal = exc
    wrapped = ValueError("import failed")
    wrapped.__cause__ = refusal
    for exc in (refusal, wrapped):
        msg = O._compile_fit_failure_message(exc)
        assert construct in msg and "does not support" in msg
        assert "trajectories stay bounded" not in msg


def test_compile_fit_failure_message_no_false_positive_on_internals():
    # 'amici_model' is an internal identifier, not a user symbol clash -> ill-posed fallback.
    msg = O._compile_fit_failure_message(RuntimeError("could not build amici_model in /tmp"))
    assert "ill-posed" in msg
    assert "reserves" not in msg


def test_edit_records_event_but_no_version(session):
    # An edit is fit-free: it logs an `edit` event and marks the change pending a fit, but does
    # NOT snapshot a version (versions are fit snapshots — issue #81).
    before = session.provenance.current_version
    _set_model(session, ["J: B => D; k3 * B;"], justification="x", references=["PMID:1"])
    assert session.provenance.current_version == before  # edit does not snapshot a version
    events = session.provenance.recent_events()
    edit = [e for e in events if e["type"] == "edit"][-1]
    assert edit["operation"] == "make_changes"
    assert edit["justification"] == "x"
    assert edit["references"][0]["input"] == "PMID:1"


def test_a_rejected_edit_never_touches_the_live_problem(session):
    """The edit builds a CANDIDATE and swaps it in only once everything passes, so a rejection
    leaves the live problem object — not merely its contents — identical."""
    before_problem = session.problem
    before_df = session.problem.parameter_df
    before_model = session.problem.model
    before_rows = session.problem.parameter_df.to_dict()

    with pytest.raises(PetabMcpError):
        O.set_model(session, "model m\n  species Z;\n  Z = 1;\nend", justification="no dynamics")

    assert session.problem is before_problem, "the live problem object was replaced"
    assert session.problem.parameter_df is before_df, "the live parameter table was replaced"
    assert session.problem.model is before_model, "the live model was replaced"
    assert session.problem.parameter_df.to_dict() == before_rows


def test_a_successful_edit_swaps_in_a_new_problem_object(session):
    """The complement: a change that passes replaces the reference rather than mutating in place,
    which is what makes the snapshot in `working_state` a valid undo."""
    before_problem = session.problem
    res = O.change_parameters(
        session,
        [{"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3}],
        justification="widen",
    )
    assert res["applied"] is True
    assert session.problem is not before_problem
    # nothing is shared with the problem it replaced — a deep copy, so no in-place edit anywhere
    # in the candidate can reach the object `working_state` snapshots for the undo
    assert session.problem.parameter_df is not before_problem.parameter_df
    assert session.problem.model is not before_problem.model


def test_a_failure_after_the_edit_applies_still_leaves_the_live_problem_alone(session, monkeypatch):
    """The candidate is swapped in only once nothing left can raise.

    The provenance write is the last thing that can fail, and `make_changes` returns on
    `applied: false` without reverting — so a swap before it would leave the working model
    carrying a change the caller was told was rejected."""
    before_problem = session.problem

    def _boom(_event):
        raise OSError("provenance write failed")

    monkeypatch.setattr(session.provenance, "append_event", _boom)
    with pytest.raises(OSError):
        O.change_parameters(
            session,
            [{"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3}],
            justification="widen",
        )

    assert session.problem is before_problem


def test_a_parameters_only_edit_that_touched_the_model_is_refused(session, monkeypatch):
    """Two things: the live model must be UNTOUCHED (the candidate is a deep copy, so an
    in-place SBML edit cannot reach it), and the edit must be refused (a parameters-only call
    skips the reconcile, so a model change through it would reach a version unchecked).

    The refusal alone is not enough — it fires after `param_edit` has run, so with a shared model
    the mutation had already landed in the working problem."""
    real = O._parameter_edit

    def _also_mutates_the_model(sess, normalized):
        inner = real(sess, normalized)

        def edit(problem):
            out = inner(problem)
            problem.model.sbml_model.getSpecies(0).setId("mutated_in_place")
            return out

        return edit

    before_ids = [
        session.problem.model.sbml_model.getSpecies(i).getId()
        for i in range(session.problem.model.sbml_model.getNumSpecies())
    ]

    monkeypatch.setattr(O, "_parameter_edit", _also_mutates_the_model)
    with pytest.raises(PetabMcpError, match="changed the MODEL"):
        O.change_parameters(
            session,
            [{"parameter_id": "k1", "lower_bound": 1e-3, "upper_bound": 1e3}],
            justification="widen",
        )

    after_ids = [
        session.problem.model.sbml_model.getSpecies(i).getId()
        for i in range(session.problem.model.sbml_model.getNumSpecies())
    ]
    assert after_ids == before_ids, "the rejected edit reached the live model"


def test_the_sigma_widening_warning_reads_an_upgraded_log10_sigma_in_its_own_units():
    """The cap is an sd on the log scale the noise is additive on; an upgraded log10 observable's
    sd is log(10)*sigma, so its sigma reaches the cap ln 10 times sooner than its raw value says."""
    import math

    import pandas as pd

    from petab_mcp import reconcile as R
    from petab_mcp.problem import WorkingProblem

    measurements = pd.DataFrame(
        {
            "observableId": ["o"] * 5,
            "experimentId": [""] * 5,
            "time": [0.0, 1.0, 2.0, 3.0, 4.0],
            "measurement": [1e2, 1e3, 1e4, 1e5, 1e6],
            "noiseParameters": ["sd_o"] * 5,
        }
    )
    # What the upgrade (`problem._from_v1`) makes of a v1 log10 observable.
    observables = pd.DataFrame(
        {
            "observableId": ["o"],
            "observableFormula": ["x"],
            "noiseFormula": ["log(10) * (noiseParameter1_o)"],
            "noiseDistribution": ["log-normal"],
            "noisePlaceholders": ["noiseParameter1_o"],
        }
    ).set_index("observableId")
    parameters = pd.DataFrame(
        {"parameterId": ["sd_o"], "lowerBound": [1e-3], "upperBound": [1e-2], "estimate": [True]}
    ).assign(nominalValue=0.1)
    problem = WorkingProblem(
        observable_df=observables, measurement_df=measurements, parameter_df=parameters
    )
    cap = R.sigma_upper_bound_cap(problem, "sd_o") / math.log(10)  # in log10 units
    assert O._warn_sigma_bound_widening(problem, "sd_o", 1.2 * cap) is not None
    assert O._warn_sigma_bound_widening(problem, "sd_o", 0.8 * cap) is None


def test_rejection_summary_names_the_reasons():
    from petab_mcp.operations import _rejection_summary

    out = _rejection_summary(
        [
            "'RAF_total' ships FIXED (estimate=0) in this problem — a known constant",
            "Extraneous parameter(s) in parameter table: {'pEGFR_Akt', 'pAkt_S6'}",
        ]
    )
    assert "resulting problem is invalid" in out  # bucket substring preserved
    assert "RAF_total" in out and "pAkt_S6" in out  # the actionable detail is IN the message
    assert "more in `issues`" not in out  # nothing elided at 2 issues


def test_rejection_summary_caps_and_says_what_it_elided():
    from petab_mcp.operations import _rejection_summary

    out = _rejection_summary([f"issue number {i}" for i in range(7)])
    assert "issue number 0" in out and "issue number 2" in out
    assert "issue number 3" not in out  # capped at 3
    assert "(+4 more in `issues`)" in out  # a truncated view never looks complete


def test_rejection_summary_collapses_multiline_libsbml_noise():
    from petab_mcp.operations import _rejection_summary

    long_sbml = (
        "libSBML Error (SBML component consistency): The value of a 'symbol' field in any "
        "<initialAssignment>\n   definition cannot also appear as the value of a "
        "'variable' field.\n   " + "x" * 400
    )
    out = _rejection_summary([long_sbml])
    assert "\n" not in out  # one line, not a wall of text
    assert len(out) < 420  # per-issue truncation actually applied


def test_rejection_summary_falls_back_when_there_is_no_error_level_issue():
    from petab_mcp.operations import _rejection_summary

    assert _rejection_summary([]) == "the resulting problem is invalid."


def test_a_seed_without_a_name_is_named_after_its_form():
    """A seed given no `name` took its agent's, so every form of one agent took one name and the
    build refused the second (PEtab-MCP#165). The agent alone keeps its name, and a name that is no
    SBML id (`S-1`) becomes one."""
    from petab_mcp import notation

    forms = {
        "BRAF": "BRAF",
        "BRAF{mut:V600E}": "BRAF_V600E",
        "EGFR{pY1068}": "EGFR_pY1068",
        "EGFR{-pY1068}": "EGFR_nopY1068",
        "A{~B, @nucleus}": "A_nucleus_noB",
        "RAF{!RAS{kinase:on}}": "RAF_RAS_kinase",
        'A{@"plasma membrane"}': "A_plasma_membrane",
        '"S-1"': "S_1",
    }
    assert {t: O.seed_name(notation.parse_agent(t)) for t in forms} == forms


def test_a_stored_seed_keeps_its_name_whatever_its_form():
    """A record stores each seed's name, so a seed named before names came from forms (`A`, for
    `A{pY10}`) is rebuilt under it, its `A_init` with it (PEtab-MCP#165)."""
    seed = {
        "name": "A",
        "agent": {"name": "A", "mods": [{"mod_type": "phosphorylation", "residue": "Y", "position": "10"}]},
        "amount": 2,
    }
    record = {
        "rows": [{"prefix": "conv", "statement": {"type": "PopulationTransition"}}],
        "bindings": {"conv": {"policy": "mass_action"}},
        "seeds": [seed],
    }
    assert O.apply_statement_edits(record, [])[2] == [seed]


_RECORD = {
    "rows": [{"prefix": "r_act", "statement": {"type": "PopulationTransition"}},
             {"prefix": "c2S", "statement": {"type": "PopulationTransition"}}],
    "bindings": {"r_act": {"policy": "mass_action"}, "c2S": {"policy": "mass_action"}},
}


def test_set_seed_takes_its_seed_flat():
    """`{"op": "set_seed", "agent": ..., "amount": ...}` was refused for not nesting under `seed`,
    14 times in 10 of 24 runs of gemot round 5 (#251)."""
    _, _, seeds, _, _, summary = O.apply_statement_edits(
        _RECORD, [{"op": "set_seed", "agent": "A", "amount": 1}]
    )
    assert seeds == [{"agent": "A", "amount": 1, "name": "A"}] and summary == ["set_seed A"]
    with pytest.raises(OperationError, match="only `set_seed` takes an `amount`"):
        O.apply_statement_edits(_RECORD, [{"op": "set_amount", "name": "A", "agent": "A",
                                           "amount": 1}])


def test_a_batch_editing_one_binding_twice_is_refused_naming_it():
    """alkan r3 sent three `rebind`s to row `c2S`: the last won, and the bounds for the others
    named ids that never existed (#251)."""
    rebind = {"op": "rebind", "prefix": "c2S", "binding": "mass_action kf=k1"}
    with pytest.raises(OperationError, match=r"`statement_edits\[0\]` edits binding 'c2S'"):
        O.apply_statement_edits(_RECORD, [rebind, {**rebind, "binding": "mass_action kf=k2"}])
    with pytest.raises(OperationError, match="edits seed 'A' already"):
        O.apply_statement_edits(_RECORD, [{"op": "set_seed", "agent": "A", "amount": 1},
                                          {"op": "remove_seed", "name": "A"}])


def test_a_control_character_in_a_prefix_or_row_is_named():
    """fujita r1 wrote `r\\r_act`, refused as "no row `r_act`" beside a list holding `r_act`
    (#251)."""
    with pytest.raises(OperationError, match=r"`prefix` 'r\\r_act' holds the control character '\\r'"):
        O.apply_statement_edits(_RECORD, [{"op": "remove_row", "prefix": "r\r_act"}])
    with pytest.raises(OperationError, match=r"`row` 'r2\\r: A becomes B' holds the control"):
        O.apply_statement_edits(_RECORD, [{"op": "add_row", "row": "r2\r: A becomes B",
                                           "binding": "mass_action"}])


# -- a name the parent defined, used but defined nowhere (#264) ------------------------------
_GLI = ["gli_on: B => GliS; k3*B;", "gli_read: A => B; k4*GliS*A;"]


def _commit(session):
    """Snapshot the working model as a version, as a fit would; its number."""
    return session.provenance.snapshot_version(
        session.model.to_antimony(), session.problem.parameter_df
    )


def _orphaned(session, extra) -> list[str]:
    """The issues of the refusal of re-authoring the base model with ``extra``."""
    from petab_mcp.errors import ValidationError

    with pytest.raises(ValidationError, match="defined nowhere") as exc:
        _set_model(session, extra)
    return exc.value.issues


def test_a_name_the_parent_defined_is_refused_when_an_edit_mints_it(session):
    """fontaine 5 v7: `gli_on` was changed to make `GliF` while a rate law still read `GliS`, and
    `GliS` became an estimated constant (fitted to 53.5, 140 nll worse) with no warning
    (PEtab-MCP#264); named in a warning, such names were fitted anyway (PEtab-MCP#324). `k_new`, a
    new name a rate law reads, is a new rate constant: not named."""
    _set_model(session, _GLI)
    v = _commit(session)
    gli_off = "gli_off: GliF => ; k_new*GliF;"
    assert _orphaned(
        session, ["gli_on: B => GliF; k3*B;", "gli_read: A => B; k4*GliS*A;", gli_off]
    ) == [
        f"`GliS` is used but defined nowhere. Version {v} had it as a species in `gli_on`, "
        "`gli_read`: define it again, or read the name that replaced it."
    ]
    result = _set_model(session, ["gli_on: B => GliF; k3*B;", gli_off])
    assert "k_new" in result["parameter_diff"]["added"]


def test_a_rule_another_version_had_is_refused_with_its_math(session):
    """63612603_106: `RSK_un`, an assignment rule of version 6, was minted and fitted, 1735.61 nll
    worse, beside a warning saying so (PEtab-MCP#324)."""
    _set_model(session, ["f := k2*A;", "r3: B => ; f*B;"])
    v = _commit(session)
    assert _orphaned(session, ["r3: B => ; f*B;"]) == [
        f"`f` is used but defined nowhere. Version {v} had it as the assignment rule "
        "`f := k2 * A`: define it again, or read the name that replaced it."
    ]


def test_a_fork_is_checked_against_the_version_it_forks(session):
    """A `base_version` fork changes that version, not HEAD: `GliS` is a species of the forked
    version only, and `k4`, a parameter there, is no definition this refusal names (#264)."""
    _set_model(session, _GLI)
    v = _commit(session)
    _set_model(session)
    _commit(session)
    session.derived_from = v
    assert _orphaned(session, ["gli_read: A => B; k4*GliS*A;"]) == [
        f"`GliS` is used but defined nowhere. Version {v} had it as a species in `gli_on`, "
        "`gli_read`: define it again, or read the name that replaced it."
    ]


def test_a_species_new_against_the_forked_version_is_warned_about(session):
    """PEtab-MCP#282, perelson 0: a `base_version` fork took "the species before this edit" from
    HEAD, so a species new against the base but present in HEAD (a phantom `Ie2`) went unwarned."""
    sink = ["J: B => D; k3 * B;", "K: D => ; k4 * D;"]
    base = _commit(session)
    _set_model(session, sink)
    _commit(session)
    again = _set_model(session, sink)  # on HEAD, `D` is not new
    assert not any("unobserved species" in w for w in again["warnings"])
    session.derived_from = base
    forked = _set_model(session, sink)
    assert any("unobserved species ['D']" in w for w in forked["warnings"])


def test_a_name_another_version_defined_is_named(session):
    """dessauges 91 forked version 32 with a rate law pasted from version 33, which read 33's
    species `Sopt`; the fork minted it as a constant and the fit inverted a gain with it, with no
    warning, since version 32 never had it (PEtab-MCP#286)."""
    _set_model(session)
    base = _commit(session)
    _set_model(session, _GLI)
    v = _commit(session)
    session.derived_from = base
    assert _orphaned(session, ["gli_read: A => B; k4*GliS*A;"]) == [
        f"`GliS` is used but defined nowhere. Version {v} had it as a species in `gli_on`, "
        f"`gli_read`, and version {base}, which this edit changes, does not: define it here too, "
        "or read the name that replaced it."
    ]


_E = ["species E in compartment_;", "E = 1;", "r4: E => ; k1*E;"]


def _said_of(result, check):
    return [m["message"] for m in result["messages"] if check in m["message"]]


@pytest.mark.parametrize(
    ("edited", "dropped"),
    [
        ("r3: A => B; k2*A;", True),
        ("r3: A => B; k2*E*A;", False),
        ("r3: A => B; k2*f; f := E*A;", False),  # read through a rule
        ("r3: A => B; k2*E;", False),  # `A` is consumed: the reactant warning names it
    ],
)
def test_a_rate_that_no_longer_reads_a_species_its_parent_read_is_named(session, edited, dropped):
    """`set_rate_law` swaps the rate alone, and a law that lost what the old one read committed
    with no word (PEtab-MCP#324)."""
    _set_model(session, [*_E, "r3: A => B; k2*E*A;"])
    v = _commit(session)
    result = _set_model(session, [*_E, edited])
    assert _said_of(result, "no longer reads") == (
        [
            f"the rate of reaction `r3` no longer reads `E`, which it read in version {v}, so it "
            "no longer changes with it. If it still acts on this reaction, read it in its rate "
            "again."
        ]
        if dropped
        else []
    )
    assert len(_said_of(result, "consumes `A`")) == (edited == "r3: A => B; k2*E;")


def _said(result, start):
    return [m["message"] for m in result["messages"] if m["message"].startswith(start)]


def test_an_edit_lists_the_estimated_parameters_it_created(session):
    """dessauges 91's `Sopt` and fujita 61's `M` were minted as estimated constants and no reply
    said so (PEtab-MCP#286). A row the edit's parent or the shipped table has is not new."""
    result = _set_model(session, ["r3: B => ; k_new*k1*B;", "r4: A => ; Sopt*A;"])
    assert _said(result, "New estimated") == ["New estimated parameter(s): `Sopt`, `k_new`."]
    assert _said(_set_model(session, ["r3: B => ; k_new*k1*B;"]), "New estimated") == []


def test_an_assignment_to_an_estimated_row_is_refused(session):
    """schwen 47's `km_nExpID1 = km_nExpID2;` was accepted with only the generic reuse warning, and
    the fit estimated the two apart, to 42650 and 1000 (PEtab-MCP#286)."""
    from petab_mcp.errors import ValidationError

    with pytest.raises(ValidationError, match="the rule `k1 := k2`, which takes no row") as exc:
        O.set_model(session, _BASE_MODEL.format(extra="").replace("k1 = 0.5", "k1 = k2"), "x")
    assert exc.value.issues == [
        "`k1 = k2` assigns `k1`, whose row is estimated: a row the fit estimates and an assignment "
        "cannot both set it. To compute `k1` from other quantities, write the rule `k1 := k2`, "
        "which takes no row; to estimate it, drop the assignment."
    ]
    session.problem.parameter_df.loc["sigma_B", "estimate"] = True
    with pytest.raises(ValidationError, match="no edit can set it: drop the assignment"):
        _set_model(session, ["sigma_B = k2;"])
    _set_model(session, ["k_rule := 2*k2;", "r3: B => ; k_rule*B;"])  # a rule takes no row


_STARTS = [
    "species S in compartment_;",
    "S = S_tot - C_init;",
    "S_tot = 2;",
    "C_init = 0.3;",
    "species C in compartment_;",
    "r3: S => C; k2*S;",
]


def test_a_start_set_without_its_parameter_names_what_still_reads_it(session):
    """oliveira 59 set the exposed and infected starts to 0, and k did not drop: the susceptible
    start still read their rows, and no message said so (PEtab-MCP#286)."""
    _set_model(session, [*_STARTS, "C = C_init;"])
    result = _set_model(session, [*_STARTS, "C = 0;"])
    assert _said(result, "`C_init`") == [
        "`C_init` no longer sets the initial amount of `C` but stays estimated, since it is still "
        "read by the initial assignment of `S`: rewrite that without it to drop its row."
    ]


@pytest.mark.parametrize(
    "rule", ["f := piecewise(A > 0, A/(A + k1), 0);", "f := piecewise(A/(A + k1), A > 0, 0);"]
)
def test_a_piecewise_with_a_value_where_its_condition_goes_is_refused(session, rule):
    """raimundez 87 wrote `piecewise(EGF > 0, EGF/(EGF + r_CET*CET), 0)`, which committed with no
    warning and scored 408 nll worse than the model it nests; the statements route refuses it
    (PEtab-MCP#286)."""
    from petab_mcp.errors import ValidationError

    extra = [rule, "r3: B => ; k2*f*B;"]
    if rule.startswith("f := piecewise(A >"):
        with pytest.raises(ValidationError) as exc:
            _set_model(session, extra)
        assert exc.value.issues == [
            "the rule for `f`: `piecewise(A > 0, A / (A + k1), 0)` has a value where a condition "
            "goes. piecewise reads (value, condition, …, otherwise): write "
            "`piecewise(A / (A + k1), A > 0, 0)`."
        ]
    else:
        assert _set_model(session, extra)["applied"]


def test_a_folded_warning_keeps_the_symbols_it_names(session):
    """bachmann 77's dead `pSTAT5n`, read by three readouts, was "1 warning(s) unchanged since
    version 7" from v8 on, and the best model kept the bug (PEtab-MCP#286). Only the model's and
    the table's ids are kept: `statements` is a word, `gone` no symbol."""
    from petab_mcp import messages as M

    said = "species `B` starts at 0 and stays 0 (`r2`, 'k2', `statements`, `gone`)."
    session.warnings_sent = {7: {(M.SOURCE_VALIDATION, said): 7}}
    out = O._unrepeated(session, [M.warning(M.SOURCE_VALIDATION, said)], 7, None)
    assert [m["message"] for m in out] == [
        "1 warning(s) unchanged since version 7, naming `B`, `r2`, `k2`."
    ]


def test_a_fold_is_against_the_changed_version_and_names_what_its_reconcile_pruned(session):
    """crauste 33's `base_version=6` edit was told its warning was "unchanged since version 7", a
    sibling's; fontaine 100's fold of "Removed species ...: `G1`, `G2`." named nothing, 23 times,
    since a pruned species is no id of the model (PEtab-MCP#328)."""
    from petab_mcp import messages as M

    said = "Removed species nothing in the model reads, with their initial amounts: `G1`."
    session.warnings_sent = {6: {}, 7: {(M.SOURCE_EDIT, said): 7}}
    one = [M.warning(M.SOURCE_EDIT, said)]
    assert O._unrepeated(session, one, 6, 8) == one
    assert session.warnings_sent[8] == {(M.SOURCE_EDIT, said): 8}
    out = O._unrepeated(session, one, 7, None, gone={"G1"})
    assert [m["message"] for m in out] == ["1 warning(s) unchanged since version 7, naming `G1`."]
