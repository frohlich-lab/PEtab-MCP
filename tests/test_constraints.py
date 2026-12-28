"""Causal constraints (:mod:`petab_mcp.constraints`, PEtab-MCP#134): claims every model must make,
traced through the network a statements record's rows expand to (:mod:`petab_mcp.tracing`).

Records are written by hand here, each row a statement in the notation, so each test says exactly
which reactions it turns on; the model a constraint is traced on is built from the record's rows as
the statements route builds it, each row under the library's own mechanism for its type. The server
tests at the end build one through ``make_changes``.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from laws import to_antimony

from petab_mcp import constraints as K
from petab_mcp import mechanisms as M
from petab_mcp import notation
from petab_mcp.errors import ValidationError
from petab_mcp.operations import OperationError
from petab_mcp.references import StubReferenceResolver
from petab_mcp.server import create_server
from petab_mcp.statements import with_defaults

YAML_PATH = Path(__file__).parent / "data" / "toy_v2" / "problem.yaml"


def _record(*rows, seeds=()) -> dict:
    """A statements record of ``rows``, each ``(prefix, statement, policy?)``, bound alone, and
    ``seeds``, each ``(name, agent, amount)``."""
    return {
        "rows": [
            {"prefix": prefix, "statement": with_defaults(K.statement_json(text))}
            for prefix, text, *_ in rows
        ],
        "bindings": {
            prefix: ({"policy": policy[0]} if policy else {})
            | {"emission": {"reaction": {}, "derived": {}}}
            for prefix, _, *policy in rows
        },
        "seeds": [
            {"name": name, "agent": notation.parse_agent(agent), "amount": amount}
            for name, agent, amount in seeds
        ],
    }


def _model(record: dict, targets: frozenset[str] = frozenset()) -> tuple:
    """The model ``record``'s rows build, seeded and never reduced, and its emissions: each row
    under its ``policy`` or the library's own mechanism for its type; ``targets`` the problem's
    condition targets."""
    from indra.statements import (
        Agent,
        Modification,
        RemoveModification,
        SelfModification,
        stmts_from_json,
    )

    rows = []
    for row in record["rows"]:
        (stmt,) = stmts_from_json([row["statement"]])
        kind = type(stmt).__name__
        if policy := record["bindings"][row["prefix"]].get("policy"):
            pass
        elif kind in ("PopulationTransition", "Conversion"):
            policy = "mass_action"
        elif (isinstance(stmt, Modification | RemoveModification)
              and not isinstance(stmt, SelfModification) and stmt.enz is None):
            policy = "basal"
        else:
            policy = M.INDRA_DEFAULT
        rows.append((stmt, policy, row["prefix"]))
    seeds = [(s["name"], Agent._from_json(s["agent"]), s["amount"]) for s in record["seeds"]]
    return to_antimony(rows, {}, seeds=seeds, targets=targets, seeded=True)


def _check(lines: list[str], record: dict, targets=frozenset()) -> dict[str, K.Verdict]:
    return K.check(K.parse(lines), record, lambda: _model(record, targets))


#: A cascade, as fujita's formulation writes it.
_CASCADE = (
    ("r1", "EGF binds EGFR"),
    ("r9", "EGFR{!EGF} autophosphorylates at Y1068"),
    ("r23", "EGFR{pY1068} phosphorylates AKT1 at S473"),
    ("r56", "AKT1{pS473} phosphorylates RPS6 at S235"),
    ("r8", "RPS6 is dephosphorylated at S235"),
)


# ----------------------------------------------------------------------------------------- read
def test_a_constraint_is_traced_on_the_network():
    """A constraint has no qualifier and one kind, traced on the network the rows expand to: EGF
    raising RPS6{pS235} holds through four rows, none of which has EGF act on RPS6. A qualifier
    does not read."""
    got = _check(["c1: EGF increases RPS6{pS235}"], _record(*_CASCADE))["c1"]
    assert got.ok and got.rows == ("r56",)
    with pytest.raises(K.ConstraintError, match="takes no `, directly` or `, indirectly`"):
        K.parse(["c1: EGF increases RPS6{pS235}, indirectly"])


def test_there_is_no_signed_negative():
    """Feedback gives a route of each sign, so `not ...` would refuse true models and push the
    agent to delete true feedback (#134, decision 3); `does not affect` reads."""
    with pytest.raises(K.ConstraintError, match="there is no `not ...`"):
        K.parse(["c1: not SOCS3 increases STAT5{pY694}"])
    (c1,) = K.parse(["c1: STAT5 does not affect EPO"]).items
    assert c1.forms[0].way is None


def test_a_constraint_names_a_cause_and_states_no_regulator():
    """A trace runs from a cause to an effect: a binding has neither. A regulator is a term of a
    row's rate, which a constraint has none of."""
    with pytest.raises(K.ConstraintError, match="names no cause and effect"):
        K.parse(["c1: A binds B"])
    with pytest.raises(K.ConstraintError, match="a constraint states no regulator"):
        K.parse(["c1: K phosphorylates S at S10, inhibited by X"])
    with pytest.raises(K.ConstraintError, match="takes no `, directly` or `, indirectly`"):
        K.parse(["c1: EPO increases SOCS3, indirectly"])


def test_activity_is_what_the_file_declares():
    """`activates` is about forms the user declares active, never inferred from the agent's rows
    (#134, decision 4): an undeclared agent's activity is refused as the file loads."""
    with pytest.raises(
        K.ConstraintError, match="activity of AKT1, and no line declares which form of it is active"
    ):
        K.parse(["c1: EGF activates AKT1"])
    got = K.parse(["a1: AKT1{pS473} is active as kinase", "c1: EGF activates AKT1"])
    (a1,) = got.active_forms
    assert a1.text == "AKT1{pS473} is active as kinase"
    # INDRA's own statement, for what reads the constraints downstream.
    assert type(a1.statement).__name__ == "ActiveForm"
    assert (a1.statement.activity, a1.statement.is_active) == ("kinase", True)
    assert a1.statement.agent.mods[0].position == "473"


def test_ids_are_unique():
    with pytest.raises(K.ConstraintError, match="id 'c1' is given twice"):
        K.parse(["c1: A increases B", "c1: B increases A"])


def test_a_file_reads_one_constraint_per_line(tmp_path):
    """A line's trailing comment is its source; a line that starts with `#` is no constraint."""
    lines = tmp_path / "constraints.txt"
    lines.write_text("# the bench's claims\nc1: A increases B  # [curated] Doe 2000\n")
    (c1,) = K.read(lines).items
    assert (c1.id, c1.text, c1.source) == ("c1", "A increases B", "[curated] Doe 2000")


# -------------------------------------------------------------------------------------- amounts
def test_an_amount_is_the_named_form_and_only_a_net_change_counts():
    """A binding moves EGFR between forms and leaves its total as it is (#134, decision 5): it
    increases EGFR{!EGF}, not EGFR."""
    record = _record(("r1", "EGF binds EGFR"))
    got = _check(["c1: EGF increases EGFR", "c2: EGF increases EGFR{!EGF}"], record)
    assert not got["c1"].ok and got["c2"].rows == ("r1",)


def test_agents_that_share_a_grounding_stay_two_agents():
    """INDRA's `Agent.matches` keys on grounding, so `statements._reaction` read a conversion
    between a gene's mRNA and its protein, both grounded to one HGNC id, as making nothing, and a
    refusal named no row changing the protein; the constraints read agents by name."""
    record = _record(("t", "X_mRNA -> X by Y"))
    for row in record["rows"]:
        for side in ("obj_from", "obj_to"):
            for agent in row["statement"][side]:
                agent["db_refs"] = {"HGNC": "1"}
    got = _check(["c1: Y increases X", "c2: Y decreases X"], record)
    assert got["c1"].rows == ("t",)
    assert not got["c2"].ok and got["c2"].why.endswith("the rows that change X are `t`")


def test_a_form_refines_another_as_indra_reads_it_by_name():
    """`refines` is INDRA's `refinement_of` on copies keyed by name: each modification the other
    asks for is matched once, a partner's own conditions count, and two agents sharing a grounding
    stay two (as INDRA keys them, bachmann's SOCS3_oe was SOCS3)."""
    from indra.statements import Agent, BoundCondition, ModCondition

    p10 = Agent("A", mods=[ModCondition("phosphorylation", "S", "10")])
    twice = Agent("A", mods=[ModCondition("phosphorylation"), ModCondition("phosphorylation")])
    assert K.refines(p10, Agent("A", mods=[ModCondition("phosphorylation")]))
    assert not K.refines(p10, twice)
    pl = Agent("L", mods=[ModCondition("phosphorylation")])
    bound = Agent("E", bound_conditions=[BoundCondition(pl)])
    assert K.refines(bound, Agent("E", bound_conditions=[BoundCondition(Agent("L"))]))
    assert not K.refines(Agent("E", bound_conditions=[BoundCondition(Agent("L"))]), bound)
    grounded = {"HGNC": "19391"}
    socs3, oe = Agent("SOCS3", db_refs=grounded), Agent("SOCS3_oe", db_refs=dict(grounded))
    assert oe.refinement_of(socs3, K._Types()) and not K.refines(oe, socs3)
    nucleus = Agent("A", location="nucleus")
    assert K.refines(nucleus, Agent("A")) and not K.refines(Agent("A"), nucleus)


def test_does_not_affect_holds_where_no_trace_moves_its_object():
    """`X does not affect Y` holds where tracing X moves no form of Y; refused, it names the rows
    that carry the change."""
    got = _check(
        ["c1: RPS6 does not affect EGF", "c2: EGF does not affect RPS6"], _record(*_CASCADE)
    )
    assert got["c1"].ok
    assert not got["c2"].ok and "r56" in got["c2"].rows
    assert got["c2"].why.startswith("tracing EGF moves RPS6 through rows")


# ---------------------------------------------------------------------------------------- trace
def test_tracing_carries_a_cascade_with_its_sign():
    """fujita's cascade: EGF's tag reaches RPS6{pS235} through four rows, and nothing lowers it, so
    the false "EGF decreases RPS6{pS235}" is refused saying what the trace reached."""
    got = _check(
        ["c1: EGF increases RPS6{pS235}", "c2: EGF decreases RPS6{pS235}"],
        _record(*_CASCADE),
    )
    assert got["c1"].ok and got["c1"].rows == ("r56",)
    assert not got["c2"].ok
    assert got["c2"].why.startswith(
        "tracing EGF through the network its rows expand to never lowers RPS6{pS235}; it reaches "
        "AKT1, EGFR, RPS6"
    )


def test_an_agent_seeded_at_a_condition_target_keeps_its_name():
    """A seed at a condition target's id names EGF's species `EGF_dose` (PEtab-MCP#192); the
    constraints still name the agent EGF, and trace it as before."""
    got = _check(
        ["c1: EGF increases RPS6{pS235}", "c2: EGF decreases RPS6{pS235}"],
        _record(*_CASCADE, seeds=[("EGF", "EGF", "EGF_dose")]),
        frozenset({"EGF_dose"}),
    )
    assert got["c1"].ok and got["c1"].rows == ("r56",)
    assert not got["c2"].ok


def test_a_tag_alone_is_no_change():
    """EGF phosphorylating EGFR tags it and leaves total EGFR as it is: only the net change of a
    target's forms counts, as a readout reads it (read by its tag, fujita's false "EGF increases
    EGFR" held)."""
    got = _check(
        ["c1: EGF increases EGFR", "c2: EGF increases EGFR{pY1068}"],
        _record(*_CASCADE),
    )
    assert not got["c1"].ok and got["c2"].ok


def test_under_feedback_both_signs_hold():
    """Under negative feedback the network moves P each way, and which way the fitted model moves
    it is the fit's to say: both hold, and neither is reported against the other (#136)."""
    record = _record(("a", "E increases P"), ("b", "P increases N"), ("c", "N decreases P"))
    got = _check(["c1: E increases P", "c2: E decreases P"], record)
    assert got["c1"].ok and got["c2"].ok and got["c2"].rows == ("c",)


def test_a_tag_follows_the_molecule_not_the_form_a_rule_reads():
    """E phosphorylating A{pS1} at S2 tags A, and the rule A{pS1} catalyses takes the tag on,
    though E leaves the amount of A{pS1} as it is: held, where the claims chain (#134) refused it.
    Deliberately so: a false acceptance costs less than a false refusal, and the lowered side,
    A{pS1} unphosphorylated at S2, is traced on only where the phosphorylated form does not do what
    it did (#136)."""
    record = _record(
        ("r0", "K phosphorylates A at S1"),
        ("r1", "E phosphorylates A{pS1} at S2"),
        ("r2", "A{pS1} phosphorylates B at S3"),
    )
    got = _check(["c1: E increases B{pS3}", "c2: E decreases B{pS3}"], record)
    assert got["c1"].ok and not got["c2"].ok


def test_a_competitor_lowers_what_it_takes_goes_on_to_make():
    """Less of something is no tag, so a decrease by mass action is traced on from what the
    traced driver took away: H sequestering C lowers what free C phosphorylates, one step after X
    makes H too (isensee's Rp8 antagonist competing with cAMP for the holoenzyme)."""
    record = _record(
        ("h", "H binds C"), ("p", "C{~H} phosphorylates S at S1"), ("m", "X increases H")
    )
    got = _check(
        ["c1: H decreases S{pS1}", "c2: X decreases S{pS1}", "c3: X increases S{pS1}"], record
    )
    assert got["c1"].ok and got["c1"].rows == ("p",)
    assert got["c2"].ok and got["c2"].rows == ("p",)
    assert not got["c3"].ok


def test_a_partner_taken_into_a_complex_that_keeps_its_part_lowers_nothing():
    """EGF binding free EGFR{pY1068} takes it away, but bound EGFR{pY1068} phosphorylates AKT1 as
    the free one did, so the loss is not traced on: traced through that phosphorylation, it read as
    EGF lowering AKT1{pS473} (#136)."""
    got = _check(["c1: EGF decreases AKT1{pS473}"], _record(*_CASCADE))
    assert not got["c1"].ok


def test_a_junction_does_not_come_back_to_its_own_form():
    """R binding free A{pS1} takes it away. Traced on, less free A{pS1} is dephosphorylated less and
    then phosphorylated less: a cycle back to the form the binding only moved, which read as
    fujita's false "RPS6 decreases AKT1{pS473}". A junction pass reads no form its seeds are."""
    record = _record(
        ("k", "K phosphorylates A at S1"),
        ("d", "A{~R} is dephosphorylated at S1"),
        ("b", "A{pS1} binds R"),
    )
    got = _check(["c1: R decreases A{pS1}", "c2: R increases A{pS1, !R}"], record)
    assert not got["c1"].ok and got["c2"].ok


def test_a_partner_a_bond_wildcard_hides_drives_a_release():
    """isensee releases PKA's catalytic subunit by a binding whose bound condition holds both ways
    (`stated`), so the release names cAMP only as "R bound to something": written out as the
    partner that site binds, cAMP hands its tag to the subunit it frees."""
    record = _record(
        ("holo", "R binds C"),
        ("occ", "R{!C} binds cAMP"),
        ("rel", "R{!cAMP} binds C", "stated"),
    )
    got = _check(["c1: cAMP increases C{~R}"], record)["c1"]
    assert got.ok and "rel" in got.rows


def test_activity_rises_with_a_declared_active_form():
    """`activates` reaches a declared active form, or lowers a declared inactive one; refused, it
    names what it is about: the declared forms, not an activity the rows never write."""
    forms = ["a1: AKT1{pS473} is active", "a2: RAF1{!drug} is inactive"]
    record = _record(*_CASCADE, ("d", "drug binds RAF1"))
    got = _check(
        [*forms, "c1: EGF activates AKT1", "c2: drug inhibits RAF1", "c3: EGF inhibits AKT1"],
        record,
    )
    assert got["c1"].ok and got["c2"].rows == ("d",)
    assert not got["c3"].ok
    assert got["c3"].why.endswith("the rows that change the activity of AKT1 are `r23`")


#: A route to BRAF and a constraint on a BRAF mutant (#164).
_RAS = (("sos1_gef", "SOS1 activates RAS"), ("ras_braf", "RAS activates BRAF"))
_MUTANT = "c1: SOS1 increases BRAF{mut:V600E, activity:on}"


def test_a_mutant_nothing_seeds_is_named_as_missing():
    """#164: a generic `RAS activates BRAF` and a `BRAF` seed form no BRAF{mut:V600E}. The refusal
    names the seed that adds it, not `ras_braf` as the row that changes it; with that seed,
    `ras_braf` carries the claim."""
    got = _check(
        [_MUTANT, "c2: SOS1 increases BRAF{pS365}"],
        _record(*_RAS, seeds=[("BRAF", "BRAF", 1)]),
    )
    assert not got["c1"].ok and got["c1"].why == (
        "the model has no species BRAF{mut:V600E, activity:on}; nothing seeds or forms it. A "
        'seed `{"name": "BRAF_V600E", "agent": "BRAF{mut:V600E}", "amount": ...}` adds one, and '
        "`ras_braf` would then reach it"
    )
    # A form of an agent the model has, which no row forms, needs a row.
    assert not got["c2"].ok and got["c2"].why.endswith("A row that forms it adds one")
    seeded = _record(*_RAS, seeds=[("BRAF", "BRAF", 1), ("BRAF_V600E", "BRAF{mut:V600E}", 1)])
    assert _check([_MUTANT], seeded)["c1"].rows == ("ras_braf",)


def test_a_mutant_named_as_its_own_agent_is_still_missing():
    """#164: agents match by name, so `BRAF_V600E`, which the trace reaches, is no
    BRAF{mut:V600E}; the refusal names the seed, not `ras_braf_mut`."""
    record = _record(
        *_RAS,
        ("ras_braf_mut", "RAS activates BRAF_V600E"),
        seeds=[("BRAF", "BRAF", 1), ("BRAF_V600E", "BRAF_V600E", "mutant_BRAF_V600E")],
    )
    got = _check([_MUTANT], record)["c1"]
    assert not got.ok and got.why.startswith("the model has no species BRAF{mut:V600E, act")
    assert got.why.endswith("adds one, and `ras_braf` would then reach it")


def test_a_subject_the_model_lacks_is_named():
    """#164: with no SOS1 the refusal names it, not "it reaches no other agent"; a `does not
    affect` from it holds."""
    record = _record(
        ("egfr_ras", "EGFR activates RAS"),
        ("ras_braf", "RAS activates BRAF"),
        seeds=[("BRAF_V600E", "BRAF{mut:V600E}", 1)],
    )
    got = _check([_MUTANT, "c2: SOS1 does not affect BRAF"], record)
    assert not got["c1"].ok and got["c1"].why == (
        "the model has no SOS1; the constraint traces from it. Agents match by name: a row or a "
        "seed that names SOS1 adds it"
    )
    assert got["c2"].ok


# -------------------------------------------------------------------------------------- enforce
def test_enforce_refuses_naming_each_constraint_it_breaks():
    constraints = K.parse(
        [
            "c1: EGF increases RPS6{pS235}",
            "c2: EGF decreases RPS6{pS235}",
        ]
    )
    record = _record(*_CASCADE)
    with pytest.raises(OperationError) as raised:
        K.enforce(constraints, record, lambda: _model(record))
    assert raised.value.cause == "constraint_violated"
    message = str(raised.value)
    assert "breaks 1 of the session's constraints" in message and "`c2`" in message
    assert "`c1`" not in message and message.endswith("NOTHING was applied.")
    with pytest.raises(OperationError, match="not built from statements"):
        K.enforce(constraints, None, None)


def test_enforce_keeps_verdicts_and_holds_what_it_could_not_trace():
    """The verdicts go with the record. A trace that cannot run refuses nothing: the constraint
    holds, unchecked, and the result says so."""
    constraints = K.parse(["c1: EGF increases RPS6{pS235}"])
    record = _record(*_CASCADE)
    kept, warning = K.enforce(constraints, record, lambda: _model(record))
    assert kept["checked"] == ["c1: EGF increases RPS6{pS235}"]
    assert kept["verdicts"] == {"c1": {"ok": True, "rows": ["r56"]}} and warning is None

    def broken():
        raise RuntimeError("no BioNetGen")

    kept, warning = K.enforce(constraints, record, broken)
    assert kept["verdicts"]["c1"]["ok"] and "no BioNetGen" in kept["verdicts"]["c1"]["unchecked"]
    assert warning.startswith("`c1` (EGF increases RPS6{pS235}) was not checked")


# --------------------------------------------------------------------------------------- server
_ENTITY_MAP = '{"A": {"name": "A"}, "B": {"name": "B"}}'


def _change(source: str, target: str, prefix: str) -> dict:
    """`make_changes`' arguments for one row, `source becomes target`, its binding given apart."""
    statement = {
        "type": "PopulationTransition",
        "source": {"name": source},
        "target": {"name": target},
    }
    return {
        "justification": f"{source} becomes {target}",
        "statements": [{"statement": statement, "prefix": prefix}],
        "bindings": {prefix: "mass_action"},
    }


def _constrained_server(tmp_path, lines: str):
    (tmp_path / "entities.json").write_text(_ENTITY_MAP)
    (tmp_path / "constraints.txt").write_text(lines)
    return create_server(
        str(YAML_PATH),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
        auto_fit=False,
        entity_map=str(tmp_path / "entities.json"),
        constraints=str(tmp_path / "constraints.txt"),
    )


def _call(mcp, name, args):
    return asyncio.run(mcp.call_tool(name, args)).structured_content


def test_make_changes_refuses_a_model_that_breaks_a_constraint(tmp_path):
    """A constraint is traced on the model the change's rows build, built again from the record it
    would commit: the refusal names the constraint and applies nothing. B made from A carries A's
    tag, so that model commits, its stored record keeps the verdicts it was checked under, and
    `list_constraints` lists them."""
    mcp = _constrained_server(tmp_path, "c1: A increases B\n")
    out = _call(mcp, "make_changes", _change("B", "A", "back"))
    assert out["applied"] is False and out["error_cause"] == "constraint_violated"
    assert "`c1` (A increases B)" in out["error"] and "never raises B" in out["error"]
    out = _call(mcp, "make_changes", _change("A", "B", "conv"))
    assert out["applied"] is True and out["committed"] is True, out
    record = json.loads((tmp_path / "prov" / "versions" / "v0" / "statements.json").read_text())
    assert record["constraints"]["verdicts"] == {"c1": {"ok": True, "rows": ["conv"]}}
    (c1,) = _call(mcp, "list_constraints", {})["constraints"]
    assert (c1["ok"], c1["rows"]) == (True, ["conv"])


@pytest.mark.parametrize(
    "verb, rate, claim, ok",
    [
        # Read in the rate as the regulator it implies, signed as the chain signs it.
        ("inhibits", "k/(1 + K*amount(subj_0))", "decreases", True),
        ("activates", "k*amount(subj_0)", "increases", True),
        ("activates", "k*amount(subj_0)", "decreases", False),
    ],
)
def test_a_chain_folded_into_a_rate_is_traced_through_it(tmp_path, verb, rate, claim, ok):
    """S acting on E, which converts A to B, folded into one rate law of that conversion, E folded
    away: S hands on its tag from the rate, so "S {claim} B" holds as the chain signs it."""
    mcp = _constrained_server(tmp_path, f"c1: S {claim} B\n")
    out = _call(mcp, "make_changes", {
        "justification": f"S {verb} E's conversion of A to B",
        "statements": [f"r1: S {verb} E", "r2: A -> B by E"],
        "bindings": {"r1+r2": "fold"},
        "mechanisms": [{"statement_type": f"{'Inhibition' if verb == 'inhibits' else 'Activation'}"
                        "+Conversion", "policy": "fold",
                        "scheme": f"obj_from() >> obj_to() @ {rate}",
                        "parameters": ["k", "K"] if "K" in rate else ["k"]}],
    })
    assert out["applied"] is ok, out
    if not ok:
        assert out["error_cause"] == "constraint_violated" and "c1" in out["error"], out


def test_the_agent_reads_the_constraints(tmp_path):
    """`list_constraints` lists them with what makes each hold on the current model, `make_changes`
    says what they do, and the server offers the statements route alone: a model built from
    Antimony states no claims to check."""
    mcp = _constrained_server(tmp_path, "a1: B{pS1} is active\nc1: A increases B  # [x] y\n")
    listed = _call(mcp, "list_constraints", {})
    (c1,) = listed["constraints"]
    assert {k: c1[k] for k in ("id", "text", "source", "ok")} == {
        "id": "c1",
        "text": "A increases B",
        "source": "[x] y",
        "ok": False,
    }
    assert c1["why"] == "no row claims anything"
    assert listed["active_forms"] == ["a1: B{pS1} is active"]
    assert _call(mcp, "describe_problem", {})["n_constraints"] == 1
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert (
        "This session holds CONSTRAINTS (`list_constraints`)" in tools["make_changes"].description
    )
    assert "antimony" not in tools["make_changes"].parameters["properties"]


def test_constraints_are_refused_without_the_statements_route_or_when_unreadable(tmp_path):
    (tmp_path / "constraints.txt").write_text("c1: A binds B\n")
    with pytest.raises(ValidationError, match="constraints need an entity_map"):
        create_server(
            str(YAML_PATH),
            provenance_dir=str(tmp_path / "p1"),
            constraints=str(tmp_path / "constraints.txt"),
        )
    (tmp_path / "entities.json").write_text(_ENTITY_MAP)
    with pytest.raises(K.ConstraintError, match="names no cause and effect"):
        create_server(
            str(YAML_PATH),
            provenance_dir=str(tmp_path / "p2"),
            entity_map=str(tmp_path / "entities.json"),
            constraints=str(tmp_path / "constraints.txt"),
        )


# -------------------------------------------------------------------------------------- updates
def test_an_update_is_told_looser_or_tighter():
    """Recorded with each update for analysis (#134, decision 6): dropping a constraint loosens the
    set, adding one tightens it, and a change of the declared active forms changes what every
    activity constraint means."""
    old = K.parse(["c1: A increases B", "c2: X does not affect Y"])
    assert K.change(old, old) == "same"
    assert K.change(old, K.parse(["c1: A increases B"])) == "looser"
    added = K.parse(["c1: A increases B", "c2: X does not affect Y", "c3: B increases C"])
    assert K.change(old, added) == "tighter"
    assert K.change(old, K.parse(["c1: B increases A"])) == "both"
    with_form = K.parse(["a1: B{pS1} is active", "c1: A increases B", "c2: X does not affect Y"])
    assert K.change(old, with_form) == "both"


def test_a_version_the_constraints_break_ranks_no_more(session):
    """The best version is rebuilt from the log without the versions the constraints in force break,
    so the new-best bar and the plateau stop rank only models that make the session's claims."""
    for version, score in ((0, 100.0), (1, 80.0), (2, 90.0)):
        session.provenance.append_event(
            {
                "type": "fit",
                "version": version,
                "neg_log_likelihood": score / 2,
                "criterion": session.criterion.name,
                "criterion_value": score,
            }
        )
    session.reseed_best(set())
    assert session.best.version == 1
    session.reseed_best({1})
    assert session.best.version == 2


def _updatable_server(tmp_path, lines: str):
    (tmp_path / "entities.json").write_text(_ENTITY_MAP)
    (tmp_path / "constraints.txt").write_text(lines)
    return create_server(
        str(YAML_PATH),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
        auto_fit=False,
        entity_map=str(tmp_path / "entities.json"),
        constraints=str(tmp_path / "constraints.txt"),
        constraint_updates="any",
    )


def test_set_constraints_exists_only_where_updates_are_on(tmp_path):
    """Updating can be turned off (#134, requirement 4): off, the default, the tool is absent."""
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
    names = {t.name for t in asyncio.run(_constrained_server(tmp_path / "a", "").list_tools())}
    assert "set_constraints" not in names
    names = {t.name for t in asyncio.run(_updatable_server(tmp_path / "b", "").list_tools())}
    assert "set_constraints" in names
    with pytest.raises(ValidationError, match="needs constraints"):
        create_server(str(YAML_PATH), provenance_dir=str(tmp_path / "c"), constraint_updates="any")


def test_an_update_flags_the_versions_it_breaks_and_holds_the_next_change_to_it(tmp_path):
    """A version committed before the update keeps its own verdicts, but under the new set it is
    flagged, cannot be restored, and the next change must make the new claims (#134, decision 7)."""
    mcp = _updatable_server(tmp_path, "c1: A increases B\n")
    out = _call(mcp, "make_changes", _change("A", "B", "conv"))
    assert out["committed"] is True, out
    refused = _call(
        mcp, "set_constraints", {"constraints": ["c1: not B increases A"], "rationale": "x"}
    )
    assert refused["applied"] is False and refused["error_cause"] == "unreadable_constraints"
    out = _call(
        mcp,
        "set_constraints",
        {"constraints": ["c1: B increases A"], "rationale": "the curator's correction"},
    )
    assert out["change"] == "both" and out["head_violates"] == ["c1"]
    assert out["violating_versions"] == {"0": ["c1"]}
    (v0,) = _call(mcp, "list_versions", {})["result"]
    assert v0["violates"] == ["c1"]
    restored = _call(mcp, "restore_version", {"version": 0})
    assert restored["ok"] is False and "breaks the session's constraints `c1`" in restored["error"]
    listed = _call(mcp, "list_constraints", {})
    assert listed["updates"] == "any"
    assert [c["text"] for c in listed["constraints"]] == ["B increases A"]
    out = _call(mcp, "make_changes", _change("A", "B", "conv2"))
    assert out["applied"] is False and out["error_cause"] == "constraint_violated"
    record = json.loads((tmp_path / "prov" / "versions" / "v0" / "statements.json").read_text())
    assert record["constraints"]["checked"] == ["c1: A increases B"]


def test_a_version_is_checked_against_a_constraint_once(tmp_path, monkeypatch):
    """A version keeps the verdicts its commit found, and one found later is remembered: tracing
    runs BioNetGen, and a version's model never changes."""
    from petab_mcp import operations

    mcp = _updatable_server(tmp_path, "c1: A increases B\n")
    out = _call(mcp, "make_changes", _change("A", "B", "conv"))
    assert out["committed"] is True, out
    built = []
    model = operations.statements_model
    monkeypatch.setattr(
        operations, "statements_model", lambda *a: built.append(a) or model(*a)
    )
    assert _call(mcp, "list_versions", {})["result"][0].get("violates") is None
    assert built == []  # read off v0's record
    update = {"constraints": ["c1: A increases B", "c2: B does not affect A"]}
    out = _call(mcp, "set_constraints", {**update, "rationale": "x"})
    assert out["violating_versions"] == {} and len(built) == 1  # c2 traced on v0, once
    _call(mcp, "list_versions", {})
    _call(mcp, "list_constraints", {})
    assert len(built) == 1


def test_a_constraint_is_credited_to_its_binding_whatever_order_its_rows_are_given_in(tmp_path):
    rows, credits = ["r1: S activates E", "r2: A -> B by E"], []
    for i, given in enumerate((rows, rows[::-1])):
        (work := tmp_path / str(i)).mkdir()
        mcp = _constrained_server(work, "c1: S increases B\n")
        out = _call(mcp, "make_changes", {
            "justification": "x", "statements": given, "bindings": {"r1+r2": "fold"},
            "mechanisms": [{"statement_type": "Activation+Conversion", "policy": "fold",
                            "parameters": ["k"],
                            "scheme": "obj_from() >> obj_to() @ k*amount(subj_0)"}]})
        assert out["applied"], out
        credits += [c["rows"] for c in _call(mcp, "list_constraints", {})["constraints"]]
    assert credits == [["r1+r2"]] * 2


def test_a_dimer_making_and_breaking_increases_no_total():
    """The activation turns D and the dimer takes and gives two of it: neither makes any."""
    record = _record(("a", "E activates D"), ("r1", "D{activity:on} binds D{activity:on}"))
    assert not _check(["c1: E increases D"], record)["c1"].ok
