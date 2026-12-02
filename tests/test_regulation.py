"""The inputs a chain folds into a row's rate, checked on the row's net rate in the model the rows
build (:mod:`petab_mcp.regulation`).

Each case builds rows through :func:`problem_sbml.to_antimony`, as `make_changes` does: J is read
off BioNetGen's expansion of every row, so a scheme is checked with the row's own agents, the
states other rows give them and its bindings, never a placeholder.
"""

from __future__ import annotations

import json
import re
import time

import pandas as pd
import pysb
import pytest
import sympy
from indra.statements import Activation, Agent, ModCondition, MutCondition, stmts_from_json

from petab_mcp import mechanisms as M
from petab_mcp import notation, problem_sbml, regulation
from petab_mcp.errors import MechanismError, ModelUpdateError
from petab_mcp.operations import bound_rows
from petab_mcp.provenance import binding_of
from petab_mcp.statements import JOIN, _REACTIONS, REGULATOR_NAME, with_defaults


def _library(definitions) -> dict:
    library = dict(M.REGISTRY)
    for definition in definitions:
        library[(definition["statement_type"], definition["policy"])] = M.written(definition, library)
    return library


def _row(row) -> dict:
    return notation.parse(row) if isinstance(row, str) else row


def _built(rows: list, *definitions: dict, times=None) -> tuple[list[dict], list]:
    """``rows`` built with ``definitions`` written, ``time`` over ``times``: the rows as
    `make_changes` reads them, and their emissions. Each is a row and its binding; rows given as a
    tuple are joined under it (``x0+p``), and a definition for the type of their last row is
    theirs instead, their types joined. Raises what `make_changes` refuses with."""
    lines, bindings, definitions = [], {}, list(definitions)
    for row, binding in rows:
        joined = row if isinstance(row, tuple) else (row,)
        lines += joined
        bindings[JOIN.join(_row(r)["prefix"] for r in joined)] = binding
        types = [_row(r)["statement"]["type"] for r in joined]
        policy = binding.split()[0] if isinstance(binding, str) else binding["policy"]
        definitions = [
            d | {"statement_type": JOIN.join(types)}
            if len(types) > 1 and (d["statement_type"], d["policy"]) == (types[-1], policy) else d
            for d in definitions
        ]
    library = _library(definitions)
    parsed = bound_rows(lines, bindings, library)
    for row in parsed:
        row["statement"] = with_defaults(row["statement"])
    stmts = stmts_from_json([row["statement"] for row in parsed])
    _, emissions = problem_sbml.to_antimony(
        [(s, row["policy"], row["prefix"], row.get("parameters"), row.get("joint"))
         for s, row in zip(stmts, parsed)],
        {}, library, times=times,
    )
    return parsed, emissions


def _build(rows: list, *definitions: dict, times=None):
    """:func:`_built`'s emissions."""
    return _built(rows, *definitions, times=times)[1]


#: The verb of the control row that implies each kind of input.
_VERB = {"inhibited": "inhibits", "activated": "activates"}


def _regulated(row: str, binding: str, on: str, *regulators: tuple[str, str]) -> tuple:
    """``row`` under ``binding``, joined after a control row of ``on`` for each of ``regulators``
    (``("inhibited", "D")``, rows ``x0``, ``x1``...): inputs its rate reads by role (``subj``, or
    ``subj_0``... for several)."""
    controls = (f"x{i}: {name} {_VERB[kind]} {on}" for i, (kind, name) in enumerate(regulators))
    return (*controls, row), binding


def _scheme(stmt_type: str, scheme: str, *parameters: str, policy: str = "written") -> dict:
    return {"statement_type": stmt_type, "policy": policy, "scheme": scheme,
            "parameters": list(parameters)}


def _rate(rate: str, *parameters: str, stmt_type="Phosphorylation", based_on="indra_default"):
    return {"statement_type": stmt_type, "policy": "written", "based_on": based_on, "rate": rate,
            "parameters": list(parameters)}


def _phospho(*regulators: tuple[str, str]) -> tuple:
    """MEK phosphorylating ERK, joined after a control row of ERK for each of ``regulators``, bound
    to the mechanism written as `written`."""
    return _regulated("p: MEK phosphorylates ERK at T202", "written", "ERK", *regulators)


#: D phosphorylating MEK at one site and dephosphorylating it at another before MEK phosphorylates
#: ERK: its two ways to ERK's rate disagree, so the chain implies `modulated by D`, read as `enz_0`.
_MODULATED = (("a: D phosphorylates MEK at S218", "b: D dephosphorylates MEK at S222",
               "p: MEK phosphorylates ERK at T202"), "written")


# ------------------------------------------------------------------------------- written rates
@pytest.mark.parametrize(
    "rate, regulator, derived",
    [
        # Reversed: an inhibitor the rate rises with, an activator it falls with.
        ("k*subj/(Ki + subj)", "inhibited", {"inhibited_by_0": "activated_by"}),
        ("k*Ki/(Ki + subj)", "activated", {"activated_by_0": "inhibited_by"}),
        # Downgraded: sneyd's Ca, which way it moves the rate depending on the constants, and a
        # switch, whose jump is no derivative.
        ("(k + Ki*subj)/(1 + subj)", "inhibited", {"inhibited_by_0": "modulated_by"}),
        ("k*piecewise(1, subj > 0, 0)", "activated", {"activated_by_0": "modulated_by"}),
        # Left as implied.
        ("k * Ki / (Ki + subj)", "inhibited", {}),
        ("k/(i*subj^6/(subj^6 + Ki^6) + 1)", "inhibited", {}),  # alkan
        ("k*subj^6/(subj^6 + Ki^6)", "activated", {}),  # alkan's driven death
        # Negative past D = 1, a rate law with no direction there (the second review of #128).
        ("k*(1 - subj)", "inhibited", {"inhibited_by_0": "modulated_by"}),
    ],
)
def test_a_regulator_is_recorded_as_the_kind_its_net_rate_shows(rate, regulator, derived):
    """The chain keeps what it implies, and the row records beside it the kind its net rate shows
    where that differs: a claim downgraded or reversed, never refused."""
    names = sorted({"k", "Ki", "i"} & set(M._RATE_TOKENS.findall(rate)))
    *_, emission = _build([_phospho((regulator, "D"))], _rate(rate, *names))
    assert emission.derived == derived


@pytest.mark.parametrize(
    "rate, derived",
    [
        # Upgraded: a modulator the rate proves a direction for.
        ("k*Ki/(Ki + enz_0)", {"modulated_by_0": "inhibited_by"}),
        ("k*enz_0", {"modulated_by_0": "activated_by"}),
        # Left unsigned: a switch, and sneyd's Ca.
        ("k*piecewise(1, enz_0 > 0, 0)", {}),
        ("(k + Ki*enz_0)/(1 + enz_0)", {}),
    ],
)
def test_a_modulator_is_recorded_as_the_kind_its_net_rate_shows(rate, derived):
    """A chain whose ways disagree implies no direction; the row records the one its net rate
    shows, if any."""
    names = sorted({"k", "Ki"} & set(M._RATE_TOKENS.findall(rate)))
    *_, emission = _build([_MODULATED], _rate(rate, *names))
    assert [a["name"] for a in emission.implied["modulated_by"]] == ["D"]
    assert emission.derived == derived


def test_a_regulator_nothing_forms_is_refused_naming_what_to_add():
    """A rate reading PTEN phosphorylated where nothing phosphorylates PTEN does not change with
    it: the model holds no such PTEN."""
    with pytest.raises(MechanismError, match=r"nothing in the model forms PTEN\{pS380\}, so the "
                       r"rate does not change with it. Add the statement that forms it"):
        _build([_phospho(("inhibited", "PTEN{pS380}"))], _rate("k/(1 + subj)", "k"))


# ------------------------------------------------------------------------------- folded chains
_SORAFENIB_RAF = {"type": "Inhibition", "subj": {"name": "sorafenib"}, "obj": {"name": "RAF"},
                  "obj_activity": "kinase"}
_RAF_MEK = {"type": "Phosphorylation", "enz": {"name": "RAF"}, "sub": {"name": "MEK"},
            "residue": "S", "position": "218"}


@pytest.mark.parametrize(
    "rate, derived",
    [
        ("k/(1 + subj_0/Ki)", {}),
        # The chain says sorafenib lowers RAF's rate; a rate rising with it is recorded so...
        ("k*subj_0/(Ki + subj_0)", {"inhibited_by_0": "activated_by"}),
        # ...as is sorafenib left a reactant, which mass action multiplies in.
        ("k", {"inhibited_by_0": "activated_by"}),
    ],
)
def test_a_chain_folded_into_a_rate_is_signed_as_the_regulator_it_implies(rate, derived):
    """"sorafenib inhibits RAF" folded into "RAF phosphorylates MEK" is "inhibited by sorafenib"
    on the last row, signed on its net rate, and only there."""
    library = _library([{"statement_type": "Inhibition+Phosphorylation", "policy": "fold",
                         "rate": rate, "parameters": [p for p in ("k", "Ki") if p in rate]}])
    stmts = stmts_from_json([with_defaults(s) for s in (_SORAFENIB_RAF, _RAF_MEK)])
    _, (e1, e2) = problem_sbml.to_antimony(
        [(s, "fold", p, None, "r1+r2") for s, p in zip(stmts, ("r1", "r2"))], {}, library
    )
    assert (e1.implied, e1.folded, e1.derived, e1.rate) == ({}, (), {}, {})
    assert [a["name"] for a in e2.implied["inhibited_by"]] == ["sorafenib"]
    assert e2.folded == ("r1",)
    assert e2.regulator_molecules == (() if "subj_0" in rate else ("inhibited_by_0",))
    assert e2.derived == derived and e2.rate["regulators"]["inhibited_by_0"]


def _chain(stmts: list[dict], rate: str, *, lone: tuple = (), entities=None, based_on=None,
           seeds=()):
    """``stmts`` as rows r1, r2... under one joint binding of a written ``rate``, each of ``lone``
    a row bound alone after them, built by `make_changes`'s builder with ``seeds``: the
    emissions."""
    stype = JOIN.join(s["type"] for s in stmts)
    library = _library([{"statement_type": stype, "policy": "fold", "rate": rate,
                         "parameters": [p for p in ("k", "K") if p in rate],
                         **({"based_on": based_on} if based_on else {})}])
    parsed = stmts_from_json([with_defaults(s) for s in [*stmts, *lone]])
    key = JOIN.join(f"r{i + 1}" for i in range(len(stmts)))
    rows = [(s, "fold", f"r{i + 1}", None, key) for i, s in enumerate(parsed[:len(stmts)])]
    rows += [(s, "indra_default", f"l{i + 1}") for i, s in enumerate(parsed[len(stmts):])]
    return problem_sbml.to_antimony(rows, entities or {}, library, seeds=list(seeds))[1]


_A_B = {"type": "Conversion", "obj_from": [{"name": "A"}], "obj_to": [{"name": "B"}]}
_DUAL = [{"type": "Phosphorylation", "enz": {"name": "MEK"}, "sub": {"name": "ERK"},
          "residue": r, "position": n} for r, n in (("T", "185"), ("Y", "187"))]
_B_C = {"type": "Conversion", "obj_from": [{"name": "B"}], "obj_to": [{"name": "C"}]}


@pytest.mark.parametrize(
    "stmts, lone, entities, match",
    [
        # B of A -> B -> C is never formed: a row taking it acts on nothing.
        ([_A_B, _B_C], [{"type": "Conversion", "obj_from": [{"name": "B"}],
                         "obj_to": [{"name": "D"}]}], None,
         r"binding 'r1\+r2' folds `B` away, every form of it, .* but row 'l1' makes or acts on it"),
        # ...and a species the problem reads in it.
        ([_RAF_MEK, {"type": "Phosphorylation", "enz": {"name": "MEK"}, "sub": {"name": "ERK"},
                     "residue": "T", "position": "185"}], [],
         {"pMEK": Agent("MEK", mods=[ModCondition("phosphorylation", "S", "218")])},
         r"folds `MEK\{pS218\}` away .* but species 'pMEK' reads it. Seed or read what"),
        # A catalyst folded out of the rule and read nowhere: its amount is no longer followed.
        ([{"type": "Activation", "subj": {"name": "C"}, "obj": {"name": "E"},
           "obj_activity": "activity"},
          {"type": "Conversion", "subj": {"name": "E"}, "obj_from": [{"name": "A"}],
           "obj_to": [{"name": "B"}]}], [{"type": "DecreaseAmount", "obj": {"name": "E"}}], None,
         r"folds `E` out of its reaction, read nowhere, .* but row 'l1' makes, changes or takes it away"),
    ],
)
def test_a_chain_is_refused_where_something_else_needs_what_it_folds_away(
    stmts, lone, entities, match
):
    with pytest.raises(MechanismError, match=match):
        _chain(stmts, "k", lone=tuple(lone), entities=entities)


@pytest.mark.parametrize(
    "stmts, lone",
    [
        # A control row folds nothing away: RAF's activity can be modelled beside it.
        ([_SORAFENIB_RAF, _RAF_MEK], [
            {"type": "Activation", "subj": {"name": "Y"}, "obj": {"name": "RAF"},
             "obj_activity": "kinase"},
            {"type": "Phosphorylation", "enz": {
                "name": "RAF", "activity": {"activity_type": "kinase", "is_active": True}},
             "sub": {"name": "X"}, "residue": "S", "position": "1"}]),
        # A row writing none of the states of ERK between its two steps acts on whatever there is.
        ([{"type": "Phosphorylation", "enz": {"name": "MEK"}, "sub": {"name": "ERK"},
           "residue": "T", "position": "185"},
          {"type": "Phosphorylation", "enz": {"name": "MEK"}, "sub": {"name": "ERK"},
           "residue": "Y", "position": "187"}], [{"type": "DecreaseAmount", "obj": {"name": "ERK"}}]),
        # What a composed step makes beside what it feeds is made by the composite.
        ([{"type": "Conversion", "obj_from": [{"name": "A"}], "obj_to": [{"name": "B"},
                                                                       {"name": "D"}]}, _B_C],
         [{"type": "DecreaseAmount", "obj": {"name": "D"}}]),
    ],
)
def test_a_chain_builds_beside_rows_that_need_nothing_it_folds_away(stmts, lone):
    _chain(stmts, "k/(1 + subj_0)" if stmts[0] is _SORAFENIB_RAF else "k", lone=tuple(lone))


_ACT_CONV = [{"type": "Activation", "subj": {"name": "C"}, "obj": {"name": "E"},
              "obj_activity": "activity"},
             {"type": "Conversion", "subj": {"name": "E"}, "obj_from": [{"name": "A"}],
              "obj_to": [{"name": "B"}]}]


@pytest.mark.parametrize(
    "extra, match",
    [
        # E folded out of A -> B, read nowhere, is a constant: no readout or seed may hold it.
        ({"entities": {"obsE": Agent("E")}},
         r"folds `E` out of its reaction, read nowhere, .* but species 'obsE' reads it"),
        ({"seeds": [("E", Agent("E"), 1.0)]},
         r"folds `E` out of its reaction, read nowhere, .* but seed 'E' starts it"),
    ],
)
def test_a_catalyst_folded_out_and_read_nowhere_is_neither_seeded_nor_read(extra, match):
    with pytest.raises(MechanismError, match=match):
        _chain(_ACT_CONV, "k", **extra)


def _fold(stmt_type: str, rate: str = "k", **more) -> dict:
    return {"statement_type": stmt_type, "policy": "fold", "rate": rate, "parameters": ["k"],
            **more}


@pytest.mark.parametrize(
    "rows, definitions, match",
    [
        # A row making B new makes it unphosphorylated, the form A -> B -> B{pS1} folds away.
        ([(("r1: A -> B", "r2: B is phosphorylated at S1"), "fold"), ("r3: C -> B", "mass_action")],
         [_fold("Phosphorylation", based_on="basal")],
         r"folds `B\{-pS1\}` away .* but row 'r3' makes or acts on it"),
        # A scheme's step acts on what another binding folds away.
        ([(("r1: A -> B", "r2: B -> C"), "fold"), (("s1: B -> X", "s2: X -> Y"), "sch")],
         [_fold("Conversion"),
          _scheme("Conversion", "obj_from_0_0() >> obj_to_0_0() @ k1\n"
                                "obj_from_0_1() >> obj_to_0_1() @ k2", "k1", "k2", policy="sch")],
         r"folds `B` away, every form of it, .* but binding 's1\+s2' makes or acts on it"),
        # A composite's catalyst reads what another binding folds away.
        ([(("r1: RAF phosphorylates MEK at S218", "r2: MEK{pS218} phosphorylates ERK at T185"),
           "fold"),
          (("p1: MEK{pS218} phosphorylates ERK2 at T185",
            "p2: MEK{pS218} phosphorylates ERK2 at Y187"), "fold")],
         [_fold("Phosphorylation")],
         r"folds `MEK\{pS218\}` away .* but binding 'p1\+p2' makes or acts on it"),
    ],
)
def test_a_chain_is_refused_where_another_binding_or_a_fresh_molecule_needs_its_form(
    rows, definitions, match
):
    with pytest.raises(MechanismError, match=match):
        _build(rows, *definitions)


@pytest.mark.parametrize(
    "rows",
    [
        # Two chains each folding MEK{pS218} out of their own rule: neither reads it.
        [(("r1: RAF phosphorylates MEK at S218", "r2: MEK{pS218} phosphorylates ERK at T185"),
          "fold"),
         (("q1: BRAF phosphorylates MEK at S218", "q2: MEK{pS218} phosphorylates ERK2 at T1"),
          "fold")],
    ],
)
def test_a_chain_builds_beside_what_needs_none_of_its_forms(rows):
    _build(rows, _fold("Phosphorylation"))


def test_a_seed_written_without_a_location_is_at_its_default_one():
    """ERK seeded in the cytoplasm, its default location, is what the composite of its move and
    its phosphorylation in the nucleus takes, not the form the move folds away."""
    _chain([{"type": "Translocation", "agent": {"name": "ERK"}, "from_location": "cytoplasm",
             "to_location": "nucleus"},
            {"type": "Phosphorylation", "enz": {"name": "MEK"},
             "sub": {"name": "ERK", "location": "nucleus"}, "residue": "T", "position": "202"}],
           "k", seeds=[("ERK", Agent("ERK"), 1.0)])


@pytest.mark.parametrize(
    "rate, implied, derived",
    [
        ("k/(1 + subj_0/K)", {"inhibited_by": ["D0"]}, {}),
        # D0 left a reactant, which mass action multiplies in: the chain reversed.
        ("k", {"inhibited_by": ["D0"]}, {"inhibited_by_0": "activated_by"}),
    ],
)
def test_an_inhibitor_of_what_the_last_row_takes_is_signed_on_its_rate(rate, implied, derived):
    """"D0 inhibits A" folded into "A becomes B" composes nothing: D0 is an inhibitor of A's
    transition, signed on its net rate."""
    pop = {"type": "PopulationTransition", "source": {"name": "A"}, "target": {"name": "B"}}
    *_, end = _chain([{"type": "Inhibition", "subj": {"name": "D0"}, "obj": {"name": "A"},
                       "obj_activity": "activity"}, pop], rate, based_on="mass_action")
    assert {k: [a["name"] for a in v] for k, v in end.implied.items()} == implied
    assert end.derived == derived


def _agent(name: str, *sites: tuple[str, str, bool]) -> dict:
    return {"name": name, "mods": [{"mod_type": "phosphorylation", "residue": r, "position": n,
                                    "is_modified": m} for r, n, m in sites]}


_W_S = {"type": "Conversion", "obj_from": [{"name": "W"}], "obj_to": [{"name": "S"}]}
_E_S = {"type": "Phosphorylation", "enz": {"name": "E"}, "sub": {"name": "S"}, "residue": "T",
        "position": "20"}


@pytest.mark.parametrize("stmts, rate, kwargs", [
    # A composite making a molecule in a written state writes it whole.
    ([_A_B | {"obj_to": [{"name": "X"}]},
      {"type": "Conversion", "obj_from": [{"name": "X"}],
       "obj_to": [_agent("B", ("S", "1", True))]}], "k", {}),
    # A molecule made new is in its default state, the unmodified S the phosphorylation takes...
    ([_W_S, _E_S], "k", {}),
    # ...and S, which the composite still makes phosphorylated, folds away only unmodified.
    ([_W_S | {"obj_to": [_agent("S", ("T", "20", False))]}, _E_S], "k",
     {"entities": {"pS": Agent("S", mods=[ModCondition("phosphorylation", "T", "20")])}}),
    # A seed leaving Y187 unwritten is ERK as the composite takes it.
    (_DUAL, "k", {"seeds": [("seed0", Agent("ERK", mods=[
        ModCondition("phosphorylation", "Y", "187", False)]), 1.0)]}),
    # Wee1 phosphorylating CDK1 at Y15 lowers CDK1{-pY15}: an inhibitor, as the row writes it.
    ([{"type": "Phosphorylation", "enz": {"name": "Wee1"}, "sub": {"name": "CDK1"},
       "residue": "Y", "position": "15"},
      {"type": "Phosphorylation", "enz": _agent("CDK1", ("Y", "15", False)), "sub": {"name": "X"},
       "residue": "S", "position": "10"}], "k/(1 + enz_0/K)", {}),
    # A binding folded with its ligand read in the rate.
    ([{"type": "Complex", "members": [{"name": "EGF"}, {"name": "EGFR"}]},
      {"type": "Phosphorylation", "enz": {"name": "EGFR", "bound_conditions": [
          {"agent": {"name": "EGF"}, "is_bound": True}]}, "sub": {"name": "S"}, "residue": "Y",
       "position": "5"}], "k*members_0_0", {}),
])
def test_a_chain_builds_where_its_rows_describe_a_faithful_model(stmts, rate, kwargs):
    *_, end = _chain(stmts, rate, **kwargs)
    assert end.rules


def test_two_chains_folding_one_intermediate_both_build():
    """A -> X -> B and B -> X -> A each fold X away; neither builds X, so neither needs it."""
    library = _library([{"statement_type": "Conversion+Conversion", "policy": "f", "rate": "k",
                         "parameters": ["k"]}])
    conv = [{"type": "Conversion", "obj_from": [{"name": a}], "obj_to": [{"name": b}]}
            for a, b in (("A", "X"), ("X", "B"), ("B", "X"), ("X", "A"))]
    stmts = stmts_from_json([with_defaults(c) for c in conv])
    problem_sbml.to_antimony(
        [(s, "f", p, None, "a+b" if p in "ab" else "c+d") for s, p in zip(stmts, "abcd")], {},
        library)


def test_a_joint_rate_reads_a_list_role_by_agent_then_statement():
    M.written({"statement_type": "Inhibition+Conversion", "policy": "f", "based_on": "mass_action",
               "rate": "k/(1 + subj_0/K)/(K + obj_from_0_1)", "parameters": ["k", "K"]},
              dict(M.REGISTRY))


def test_a_binding_folded_with_nothing_read_leaves_nothing_driving_it():
    with pytest.raises(MechanismError, match=r"row 'r1' folds into the rate of row 'r2' with "
                                             r"nothing carrying its effect"):
        _chain([{"type": "Complex", "members": [{"name": "EGF"}, {"name": "EGFR"}]},
                {"type": "Phosphorylation", "enz": {"name": "EGFR", "bound_conditions": [
                    {"agent": {"name": "EGF"}, "is_bound": True}]}, "sub": {"name": "S"},
                 "residue": "Y", "position": "5"}], "k")


def test_a_step_composed_into_a_removal_removes_what_the_step_took():
    """`A -> B by E` folded into "B is degraded" is E removing A: the composite takes A away, and E
    speeds it."""
    *_, end = _chain([{"type": "Conversion", "subj": {"name": "E"}, "obj_from": [{"name": "A"}],
                       "obj_to": [{"name": "B"}]}, {"type": "DecreaseAmount", "obj": {"name": "B"}}],
                     "k")
    assert [(a["name"], e) for a, e in end.reaction["makes"]] == [("A", -1)]
    assert {k: [a["name"] for a in v] for k, v in end.implied.items()} == {"activated_by": ["E"]}
    assert end.derived == {}


def test_an_input_the_last_row_takes_part_in_stays_unsigned():
    """"A inhibits E" folded into "A -> B by E": A is what the reaction takes, so its effect as an
    inhibitor of E cannot be told from its effect as a reactant, and the chain claims none."""
    *_, end = _chain([{"type": "Inhibition", "subj": {"name": "A"}, "obj": {"name": "E"},
                       "obj_activity": "activity"},
                      {"type": "Conversion", "subj": {"name": "E"}, "obj_from": [{"name": "A"}],
                       "obj_to": [{"name": "B"}]}], "k/(1 + subj_0/K)")
    assert end.implied == {} and end.derived == {}


def test_a_chain_is_signed_on_its_rules_as_written(monkeypatch):
    """The reduction makes RAF, a catalyst no rule changes, a rate factor of ERK's step; the chain
    is signed on the rules as written, RAF a reactant of it."""
    seen = []
    record = regulation.record

    def spy(model, *args, **kwargs):
        seen.append({str(r.rule_expression) for r in model.rules})
        return record(model, *args, **kwargs)

    monkeypatch.setattr(regulation, "record", spy)
    *_, end = _chain([_RAF_MEK, {"type": "Phosphorylation", "enz": {"name": "MEK"},
                                 "sub": {"name": "ERK"}, "residue": "T", "position": "185"}], "k")
    assert seen == [{"ERK(T185='u') + RAF() >> ERK(T185='p') + RAF()"}]
    assert end.rate["regulators"]["activated_by_0"]


_DRUG_MEK = ["r1: Drug inhibits MEK", "r2: MEK phosphorylates ERK at T202"]


def _scheme_chain(rows: list[str], scheme: str, *parameters: str):
    """``rows`` under one joint binding of a written ``scheme``, built by `make_changes`'s
    builder: the last row's emission."""
    end = _row(rows[-1])["statement"]["type"]
    return _build([(tuple(rows), "joint")], _scheme(end, scheme, *parameters, policy="joint"))[-1]


@pytest.mark.parametrize(
    "scheme, parameters, molecules, derived",
    [
        # Drug sequesters MEK, which acts only free of it.
        ("enz_1(subj_0=None) + subj_0(enz_1=None) | enz_1(subj_0=1) % subj_0(enz_1=1) @ kon, koff\n"
         "enz_1(subj_0=None) + sub_1(mod_1='off') >> enz_1(subj_0=None) + sub_1(mod_1='on') @ kc",
         ("kon", "koff", "kc"), ("inhibited_by_0",), {}),
        # Drug read as an amount, lowering the rate...
        ("enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kc/(1 + amount(subj_0))",
         ("kc",), (), {}),
        # ...or raising it, the chain reversed.
        ("enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kc*amount(subj_0)",
         ("kc",), (), {"inhibited_by_0": "activated_by"}),
    ],
)
def test_a_joint_scheme_folds_a_row_it_writes_no_step_for(scheme, parameters, molecules, derived):
    """"Drug inhibits MEK" joined to "MEK phosphorylates ERK" by a scheme writing no step of its
    own is folded as a rate folds it: "inhibited by Drug", bound or read, signed on the net rate."""
    end = _scheme_chain(_DRUG_MEK, scheme, *parameters)
    assert [a["name"] for a in end.implied["inhibited_by"]] == ["Drug"]
    assert (end.folded, end.regulator_molecules, end.derived) == (("r1",), molecules, derived)
    assert end.rate["regulators"]["inhibited_by_0"]


def test_a_joint_scheme_reads_no_input_that_takes_part_or_that_a_folded_row_changes():
    """ERK, which MEK phosphorylates, takes part in the reaction, so it is no input; RAF, which a
    folded row changes, is one only where the scheme reads it."""
    erk = _scheme_chain(["x: ERK inhibits MEK", "p: MEK phosphorylates ERK at T202"],
                        "enz() + sub(mod_1='off') >> enz() + sub(mod_1='on') @ kc/(1 + amount(subj))",
                        "kc")
    assert (erk.implied, erk.regulator_molecules) == ({}, ())
    raf = _scheme_chain(
        ["x: D inhibits RAF", "r: RAF phosphorylates MEK at S218", "p: MEK phosphorylates ERK at T202"],
        "sub_1() + sub_2(mod_2='off') >> sub_1() + sub_2(mod_2='on') @ kc/(1 + amount(subj))", "kc")
    assert {k: [a["name"] for a in v] for k, v in raf.implied.items()} == {"inhibited_by": ["D"]}


def test_a_joint_scheme_reads_its_input_only_as_its_row_writes_it():
    with pytest.raises(MechanismError, match=r"reads `amount\(C\(S1='u'\)\)`, a form of its "
                                             r"input C that no row names"):
        _scheme_chain(["x: C{pS1} activates A", "conv: A becomes B"],
                      "source() >> target() @ k*amount(subj)/(1 + amount(C(S1='u')))", "k")


def test_a_binding_reads_no_name_the_model_builds():
    library = _library([])
    with pytest.raises(MechanismError, match=r"binds 'conv_k' over '__s1', a name the model builds"):
        problem_sbml.to_antimony(
            [(stmts_from_json([with_defaults({"type": "PopulationTransition",
                                              "source": {"name": "A"},
                                              "target": {"name": "B"}})])[0],
              "mass_action", "conv", {"k": "kk*__s1"})], {}, library)


def test_a_joint_scheme_refuses_a_row_it_drops_without_effect():
    with pytest.raises(MechanismError, match=r"no rule of the scheme makes row 'r1''s claim, .* "
                                             r"it has no subject to read"):
        _scheme_chain(["r1: C -> D + E", "r2: D -> X"], "obj_from_1() >> obj_to_1() @ k", "k")
    with pytest.raises(MechanismError, match=r"no rule of the scheme makes row 'r1''s claim, .* "
                                             r"it has no subject to read"):
        _scheme_chain(["r1: E is degraded", "r2: S -> P by E"],
                      "subj_1() + obj_from_0_1() >> subj_1() + obj_to_0_1() @ k", "k")
    with pytest.raises(MechanismError, match=r"its subject S taking part in it, but the scheme "
                                             r"reads S nowhere, nor binds it where the reaction "
                                             r"cannot run"):
        _scheme_chain(["x: S inhibits C", "p: S -> T by C"],
                      "subj_1() + obj_from_1() >> subj_1() + obj_to_1() @ k", "k")


_ON_OFF = ("x: C inhibits E", "y: K activates E", "r: E{activity:on} phosphorylates A at S1")
_STEPS = ("subj_1() + obj_1(activity='inactive') >> subj_1() + obj_1(activity='active') @ ka\n"
          "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc")


@pytest.mark.parametrize(
    "rows, scheme, parameters, extra, match",
    [
        # A control row's step that also phosphorylates A: C would drive A, which no row claims.
        (_ON_OFF, "subj_0() + obj_0(activity='active') + sub_2(mod_2='off') >> "
                  "subj_0() + obj_0(activity='inactive') + sub_2(mod_2='on') @ ki\n" + _STEPS,
         ("ki", "ka", "kc"), (), r"rule 'x_y_r_r0' makes row 'x''s claim and also changes A"),
        # A, which the reaction takes, read so its rate rises with the A inhibiting E.
        (("r1: A inhibits E", "r2: A -> B by E"),
         "subj_1() + obj_from_0_1() >> subj_1() + obj_to_0_1() @ k*amount(subj_0)", ("k",), (),
         r"by row 'r1', A lowers the reaction of row 'r2', but the rate of rule 'r1_r2_r0' rises "
         r"as A rises, beside what mass action does"),
        # H's own phosphorylation, then its inhibition of A, both folded with H read nowhere.
        (("r1: H autophosphorylates at S40", "r2: H inhibits A", "r3: A -> B by D"),
         "subj_2() + obj_from_0_2() >> subj_2() + obj_to_0_2() @ k", ("k",), (),
         r"no rule of the scheme makes row 'r1''s claim, .* the scheme reads H nowhere"),
        # B in a step of its own is no molecule of the reaction its GEF row drives.
        (("r1: B is phosphorylated at Y30", "r2: B is a GEF for K", "r3: K{gtpbound:off} inhibits F",
          "r4: F is degraded"), "obj_3() >> None @ k\nsub_0(mod_0='off') >> sub_0(mod_0='on') @ kp",
         ("k", "kp"), (), r"row 'r2' raises what K drives, but row 'r3' takes "
                          r"`K\{gtpbound:off\}`, the form 'r2' starts from"),
    ],
)
def test_a_joint_scheme_is_refused_where_a_row_has_no_effect_or_one_it_does_not_claim(
    rows, scheme, parameters, extra, match
):
    end = _row(rows[-1])["statement"]["type"]
    with pytest.raises(MechanismError, match=match):
        _build([(tuple(rows), "joint"), *extra], _scheme(end, scheme, *parameters, policy="joint"))


@pytest.mark.parametrize(
    "rows, scheme, parameters",
    [
        # C's and K's steps, each changing E's activity alone.
        (_ON_OFF, "subj_0() + obj_0(activity='active') >> subj_0() + obj_0(activity='inactive') "
                  "@ ki\n" + _STEPS, ("ki", "ka", "kc")),
        # S, which the reaction takes, sequestering its catalyst: read as a molecule it binds.
        (("x: S inhibits C", "p: S -> T by C"),
         "subj_0(subj_1=None) + subj_1(subj_0=None) | subj_0(subj_1=1) % subj_1(subj_0=1) "
         "@ kon, koff\n"
         "subj_1(subj_0=None) + obj_from_0_1() >> subj_1(subj_0=None) + obj_to_0_1() @ k",
         ("kon", "koff", "k")),
        # The input read by its form written out, as its row writes it.
        (("x: C{pS1} activates A", "y: K phosphorylates C at S1", "conv: A becomes B"),
         "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kp\n"
         "source_2() >> target_2() @ k*amount(C(S1='p'))", ("kp", "k")),
    ],
)
def test_a_joint_scheme_builds_where_each_row_leaves_its_claimed_effect(rows, scheme, parameters):
    end = _row(rows[-1])["statement"]["type"]
    _build([(tuple(rows), "joint")], _scheme(end, scheme, *parameters, policy="joint"))


def test_a_rate_reading_what_its_chain_folds_away_reads_nothing():
    """B of A -> B -> C is formed nowhere, nor seeded: a rate reading it reads 0 throughout."""
    with pytest.raises(MechanismError, match=r"its rate reads `amount\(B\(\)\)`, but nothing in "
                                             r"the model forms it"):
        _chain([_A_B, _B_C], "k*obj_to_0_0")


def test_what_only_folded_rows_name_is_no_species():
    """B of A -> B -> C is formed nowhere, so it is not seeded to sit inert."""
    library = _library([{"statement_type": "Conversion+Conversion", "policy": "fold",
                         "rate": "k", "parameters": ["k"]}])
    stmts = stmts_from_json([with_defaults(c) for c in (_A_B, _B_C)])
    antimony, _ = problem_sbml.to_antimony(
        [(s, "fold", p, None, "r1+r2") for s, p in zip(stmts, ("r1", "r2"))], {}, library)
    assert "B_init" not in antimony and "A_init" in antimony


def test_a_chain_input_nothing_forms_is_refused_pointing_at_the_folded_rows():
    """The last row states no regulator to leave out: the input is the folded row's."""
    library = _library([{"statement_type": "Inhibition+Phosphorylation", "policy": "fold",
                         "rate": "k/(1 + subj_0/Ki)", "parameters": ["k", "Ki"]}])
    phospho = {"mod_type": "phosphorylation", "residue": "S", "position": "1", "is_modified": True}
    upstream = _SORAFENIB_RAF | {"subj": {"name": "sorafenib", "mods": [phospho]}}
    stmts = stmts_from_json([with_defaults(s) for s in (upstream, _RAF_MEK)])
    with pytest.raises(MechanismError, match=r"row 'r2': its rate reads `inhibited by "
                       r"sorafenib\{pS1\}`, but nothing in the model forms .* or rewrite the rows "
                       r"folded into its rate \(r1\)$"):
        problem_sbml.to_antimony(
            [(s, "fold", p, None, "r1+r2") for s, p in zip(stmts, ("r1", "r2"))], {}, library
        )


def test_an_input_a_chain_takes_as_a_reactant_is_signed_as_the_regulator_it_implies():
    """RAF left out of the rate of RAF -> MEK -> ERK is a reactant, which mass action multiplies
    in: the "activated by RAF" the chain implies, shown on ERK's net rate."""
    library = _library([{"statement_type": "Phosphorylation+Phosphorylation", "policy": "fold",
                         "rate": "k", "parameters": ["k"]}])
    mek_erk = {"type": "Phosphorylation", "enz": {"name": "MEK"}, "sub": {"name": "ERK"},
               "residue": "T", "position": "185"}
    stmts = stmts_from_json([with_defaults(s) for s in (_RAF_MEK, mek_erk)])
    _, (_, e2) = problem_sbml.to_antimony(
        [(s, "fold", p, None, "r1+r2") for s, p in zip(stmts, ("r1", "r2"))], {}, library
    )
    assert [a["name"] for a in e2.implied["activated_by"]] == ["RAF"]
    assert e2.regulator_molecules == ("activated_by_0",)
    assert e2.derived == {} and e2.rate["regulators"]["activated_by_0"]


# ------------------------------------------------------------------------------- schemes
#: Michaelis and Menten's two steps, each rate open to an input, for MEK's row joined after one
#: control row.
_TWO_STEPS = (
    "enz(sub=None) + sub(enz=None, mod_1='off') | enz(sub=1) % sub(enz=1, mod_1='off') "
    "@ {kf}, {kr}\n"
    "enz(sub=1) % sub(enz=1, mod_1='off') >> enz(sub=None) + sub(enz=None, mod_1='on') @ {kc}"
)
_SLOWED = "/(1 + amount(subj)/Ki)"
_SPED = "*(1 + amount(subj)/Ki)"


def _at(scheme: str, i: int) -> str:
    """``scheme``, of MEK's row, for that row at position ``i`` of its binding: each of its roles
    and its `mod` read by that position."""
    return re.sub(r"\b(enz|sub)\b", rf"\1_{i}", scheme).replace("mod_1", f"mod_{i}")


def _two_steps(**rates):
    rates = {"kf": "kf", "kr": "kr", "kc": "kc"} | rates
    scheme = _scheme("Phosphorylation", _TWO_STEPS.format(**rates), "kf", "kr", "kc", "Ki")
    return _build([_phospho(("inhibited", "I"))], scheme)


@pytest.mark.parametrize(
    "rates",
    [
        {"kc": "kc" + _SLOWED},  # the catalytic step slowed
        {"kr": "kr" + _SPED},  # unbinding sped: less complex to turn over
        {"kf": "kf" + _SLOWED, "kr": "kr" + _SLOWED, "kc": "kc" + _SLOWED},  # every step slowed
    ],
)
def test_an_inhibitor_of_a_scheme_of_several_steps_lowers_its_net_rate(rates):
    """PEtab-MCP#125: whether a step's rate speeds the reaction depends on where the step sits,
    so a scheme is checked on its net rate, its intermediates steady and its products absent."""
    _two_steps(**rates)


def test_a_regulator_that_moves_the_net_rate_the_other_way_is_recorded_so():
    """Slowing unbinding leaves more complex to turn over: it speeds the reaction, whatever its
    own rate does, so the inhibitor the chain implies is recorded as an activator."""
    *_, emission = _two_steps(kr="kr" + _SLOWED)
    assert emission.derived == {"inhibited_by_0": "activated_by"}


def test_a_modulator_of_a_scheme_takes_the_direction_of_its_net_rate():
    """The net rate decides, as for a signed input: slowing unbinding activates."""
    for rates, kind in (({"kc": "kc" + _SLOWED}, "inhibited_by"),
                        ({"kr": "kr" + _SLOWED}, "activated_by")):
        scheme = _TWO_STEPS.format(**{"kf": "kf", "kr": "kr", "kc": "kc"} | rates)
        *_, emission = _build([_MODULATED], _scheme(
            "Phosphorylation", _at(scheme, 2).replace("amount(subj)", "amount(enz_0)"),
            "kf", "kr", "kc", "Ki"))
        assert emission.derived == {"modulated_by_0": kind}


def test_a_binding_line_written_dissociation_first_is_the_same_scheme():
    """review of #128, netrate t2: `ES | E + S` read as written held the complex as a reactant, so
    an inhibitor of binding read as not moving J at all."""
    scheme = (
        "enz(sub=1) % sub(enz=1, mod_1='off') | enz(sub=None) + sub(enz=None, mod_1='off') @ kr, "
        "kf" + _SLOWED + "\n"
        "enz(sub=1) % sub(enz=1, mod_1='off') >> enz(sub=None) + sub(enz=None, mod_1='on') @ kc"
    )
    _build([_phospho(("inhibited", "I"))],
           _scheme("Phosphorylation", scheme, "kf", "kr", "kc", "Ki"))


def test_a_step_into_a_dead_end_inhibits():
    """No rule on a step's own rate gets this one: a step pointing forward, parking the enzyme in a
    form that makes nothing, slows the reaction as it speeds."""
    dead_end = (
        "enz(sub=None, conf='open') + sub(enz=None, mod_1='off') | "
        "enz(sub=1, conf='open') % sub(enz=1, mod_1='off') @ kf, kr\n"
        "enz(sub=1) % sub(enz=1, mod_1='off') >> enz(sub=None) + sub(enz=None, mod_1='on') @ kc\n"
        "enz(sub=None, conf='open') | enz(sub=None, conf='shut') @ kd*(1 + amount(subj)/Ki), kb"
    )
    _build([_phospho(("inhibited", "I"))],
           _scheme("Phosphorylation", dead_end, "kf", "kr", "kc", "kd", "kb", "Ki"))


def test_a_row_without_one_net_rate_claims_nothing():
    """A scheme that also destroys its substrate is two reactions at unrelated rates: no one net
    rate, so no regulator is signed, whichever way its rules read it."""
    branched = (
        "enz() + sub(mod_1='off') >> enz() + sub(mod_1='on') @ kc/(1 + amount(subj)/Ki)\n"
        "enz() + sub(mod_1='off') >> enz() @ kd"
    )
    for rate in ("kc/(1 + amount(subj)/Ki)", "kc*amount(subj)/Ki"):
        *_, end = _build([_phospho(("inhibited", "I"))], _scheme(
            "Phosphorylation", branched.replace("kc/(1 + amount(subj)/Ki)", rate), "kc", "kd", "Ki"))
        assert "two reactions, with no one net rate" in end.rate["none"]
        assert end.derived == {"inhibited_by_0": "modulated_by"}


#: A GTPase cycle: a GEF turns obj_from into obj_to, a GAP turns it back.
_CYCLE = (
    "obj_from() >> obj_to() @ kf*amount(subj_0){allo}\n"
    "obj_to() >> obj_from() @ kgap{basal}"
)


def _cycle(allo="", basal="", regulators=(("activated", "SOS"),)):
    parameters = ["kf", "kgap"] + (["allo"] if allo else []) + (["kb"] if basal else [])
    return _build([_regulated('c: RAS{-mod"GTP"} -> RAS{mod"GTP"}', "written", "RAS", *regulators)],
                  _scheme("Conversion", _CYCLE.format(allo=allo, basal=basal), *parameters))


def test_a_cycle_back_to_its_substrate_is_checked_on_its_forward_step():
    """An agent's RAS cycle (`ras_gef`) was refused as making nothing: its step
    back makes obj_from again, so obj_from read as an intermediate and nothing as a reactant. It is
    the conversion's input, which the statement says; with obj_to absent the step back is silent."""
    _cycle()
    # ras_gef3: the GEF sped by RAS-GTP, the reaction's own product: feedback, refused (round
    # twenty-two reads it by form, as the rate path does).
    with pytest.raises(MechanismError, match=r"which row 'c' makes, drives its reaction"):
        _cycle(allo="*(1 + allo*amount(subj_1))", basal="\nobj_from() >> obj_to() @ kb",
               regulators=(("activated", "SOS"), ("activated", 'RAS{mod"GTP"}')))
    *_, reversed_ = _cycle(regulators=(("inhibited", "SOS"),))
    assert reversed_.derived == {"inhibited_by_0": "activated_by"}


def test_a_scheme_gated_on_a_state_other_rows_give_is_checked_on_the_real_row():
    """Eight one-rule agent schemes (`mek_act_braf`, `egfr_act2`, ...) write a site in one
    state (`enz(gtpbound='active')`) whose other states other rows give: a placeholder statement
    could not build them, the row as built does."""
    gef = ({"statement": {"type": "Gef", "gef": {"name": "SOS"}, "ras": {"name": "KRAS"}},
            "prefix": "gef"}, {"policy": "indra_default"})

    def gated(rate):
        scheme = _scheme("Phosphorylation", "enz(gtpbound='active') + sub(mod_1='off') >> "
                         f"enz(gtpbound='active') + sub(mod_1='on') @ {rate}", "kf")
        return _build([gef, _regulated("p: KRAS phosphorylates RAF at S338", "written", "RAF",
                                       ("activated", "X"))], scheme)

    assert gated("kf*amount(subj)")[-1].derived == {}
    assert gated("kf/(1 + amount(subj))")[-1].derived == {"activated_by_0": "inhibited_by"}


#: A binding written as two one-way lines (isensee's `camp_release*`), and its two sides, joined
#: after a control row.
_BOUND = "members_0_1(members_1_1=1) % members_1_1(members_0_1=1)"
_FREE = "members_0_1(members_1_1=None) + members_1_1(members_0_1=None)"
#: A binding of A and B, X's control row of A joined before it.
_BINDS = _regulated("b: A binds B", "written", "A", ("inhibited", "X"))


def _binding(on, off):
    return _build([_BINDS],
                  _scheme("Complex", f"{_FREE} >> {_BOUND} @ {on}\n{_BOUND} >> {_FREE} @ {off}",
                          "kf", "kr", "K"))


#: What an input of a binding's way back alone (sweep-55max a1, a2) is refused with, and the
#: Conversion it is told to join a row of X to instead.
_DISSOCIATION = (
    r"reads `inhibited by X` only in `A % B >> A \+ B`, the dissociation, and the net rate of its "
    r"reaction, its products absent, does not change with it: a chain's input is about the "
    r"reaction of its last row\. That step is a row of its own, `A\{!B\} -> A \+ B`: join a row "
    r"of X acting on A to it instead\. Or rewrite the rows folded into its rate \(x0\)"
)
_APART = _scheme(
    "Conversion",
    "obj_from(obj_to_1_1=1) % obj_to_1_1(obj_to_0_1=1) >> obj_to_0_1(obj_to_1_1=None) + "
    "obj_to_1_1(obj_to_0_1=None) @ kr*(1 + amount(subj)/K)",
    "kr", "K", policy="apart",
)


def test_a_binding_written_as_two_lines_has_a_net_rate():
    """sweep-55max: the members, made by the way back and used by the way on, read as
    intermediates, so a binding as two lines had no J where the same as one `|` line had one."""
    _binding("kf/(1 + amount(subj)/K)", "kr*K")  # a4


def test_a_regulator_of_the_way_back_alone_names_the_dissociation_and_its_row_builds():
    """With its complex absent a binding does not come apart, so what speeds only its way back
    (a2) leaves J as it is: the agent drives the dissociation, a statement of its own. X's row
    joined to the row the refusal names builds."""
    with pytest.raises(MechanismError, match=_DISSOCIATION):
        _binding("kf*K", "kr*(1 + amount(subj)/K)")
    _build([("b: A binds B", "indra_default"),
            _regulated("u: A{!B} -> A + B", "apart", "A", ("activated", "X"))], _APART)


def test_a_reversible_step_is_read_both_ways_on_its_own_row():
    """With its product absent a step does not run back, so what slows only its way back claims
    nothing a regulator of the reaction does (sweep-55max a1)."""
    def binding(kf, kr):
        return _build([_BINDS],
                      _scheme("Complex", f"{_FREE} | {_BOUND} @ {kf}, {kr}", "kf", "kr", "Ki"))

    binding("kf" + _SLOWED, "kr" + _SLOWED)
    with pytest.raises(MechanismError, match=_DISSOCIATION):
        binding("kf", "kr" + _SPED)


#: A drug that sequesters the enzyme, which acts only free of it (PEtab-MCP#140).
_DRUG_BINDS = "enz(subj=None) + subj(enz=None) | enz(subj=1) % subj(enz=1) @ kon, koff\n"
_FREE_ACTS = "enz(subj=None) + sub(mod_1='off') >> enz(subj=None) + sub(mod_1='on') @ kc"


def _sequestered(scheme=_DRUG_BINDS + _FREE_ACTS, rows=(), on="MEK"):
    """MEK phosphorylating ERK under ``scheme``, joined after `Drug inhibits <on>`."""
    return _build([_regulated("p: MEK phosphorylates ERK at T202", "written", on,
                              ("inhibited", "Drug")), *rows],
                  _scheme("Phosphorylation", scheme, "kon", "koff", "kc"))


def test_a_regulator_a_scheme_binds_is_held_at_its_free_amount():
    """PEtab-MCP#140: a drug sequestering its enzyme (E + I <-> EI) is checked as any regulator,
    held as a ligand at its free amount with the enzyme free and bound the intermediates, so J has
    the textbook shape kc*S*E_total/(1 + I/K_I), K_I = koff/kon, and the claim stands as implied."""
    *_, emission = _sequestered()
    assert emission.derived == {}
    rate = regulation.restored(emission.rate)
    by_name = {s.name: s for s in rate.value.free_symbols}
    of = {next(iter(kind.values())): by_name[name]
          for name, kind in emission.rate["names"].items() if name in by_name}
    drug, erk, total = of["[Drug(mek=None)]"], of["[ERK(T202='u')]"], of["total0"]
    kc, kon, koff = of["x0_p_kc"], of["x0_p_kon"], of["x0_p_koff"]
    assert sympy.simplify(rate.value - kc * erk * total / (1 + drug / (koff / kon))) == 0
    assert rate.regulators == {"inhibited_by_0": (drug,)}


def test_a_binding_that_speeds_the_reaction_records_an_activator():
    """Where only the enzyme bound to the drug acts, J rises with it: the inhibitor implied is
    recorded as the activator its rate shows, as one read in a rate is."""
    *_, emission = _sequestered(
        _DRUG_BINDS + "enz(subj=1) % subj(enz=1) + sub(mod_1='off') >> "
        "enz(subj=1) % subj(enz=1) + sub(mod_1='on') @ kc"
    )
    assert emission.derived == {"inhibited_by_0": "activated_by"}


@pytest.mark.parametrize(
    "scheme, on, binding, bound_read",
    [
        # The enzyme acts bound or free alike: no rule reads the bond.
        (_DRUG_BINDS + "enz() + sub(mod_1='off') >> enz() + sub(mod_1='on') @ kc", "MEK",
         "MEK + Drug | MEK % Drug", False),
        # It sequesters the substrate, whose free amount J holds.
        ("sub(subj=None) + subj(sub=None) | sub(subj=1) % subj(sub=1) @ kon, koff\n"
         "enz() + sub(mod_1='off', subj=None) >> enz() + sub(mod_1='on', subj=None) @ kc", "ERK",
         "ERK + Drug | ERK % Drug", True),
    ],
)
def test_a_bound_regulator_its_net_rate_does_not_change_with_is_refused_naming_the_binding(
    scheme, on, binding, bound_read
):
    with pytest.raises(MechanismError, match=(
        rf"row 'p': 'written' binds `inhibited by Drug` in `{re.escape(binding)}`, and the net "
        r"rate of its reaction, its products absent, does not change with it\. Bound, an input "
        r"changes that rate where a form it binds reacts otherwise than the free one, as where a "
        r"step takes only the free enzyme; bound to a reactant it does not, since that rate holds "
        r"the free reactant at its amount\. Or rewrite the rows folded into its rate \(x0\)$"
        if bound_read else
        r"the scheme reads Drug nowhere, and binds it where no other rule reads that bond: bound, "
        r"an input acts where a form it binds reacts otherwise than the free one"
    )):
        _sequestered(scheme, on=on)


def test_the_complex_a_bound_regulator_forms_is_the_one_the_partner_notation_reads():
    """Its sites are named as `MEK{!Drug}` names them, so a row degrading `MEK{!Drug}` reads the
    complex: one whose rules read no species is refused at build."""
    _sequestered(rows=[("d: MEK{!Drug} is degraded", "indra_default")])


def test_a_regulator_of_what_the_reaction_makes_names_its_degradation_and_its_row_builds():
    """sweep-55max c1: a repressor that speeds mRNA decay does not change the rate of synthesis.
    Signed on mRNA's steady state it would read as an inhibitor of `TF increases mRNA`; it drives
    the degradation, a DecreaseAmount row, to which Rep's row joined builds."""
    with pytest.raises(MechanismError, match=(
        r"reads `inhibited by Rep` only in `mRNA >> None`, mRNA's degradation, and the net rate of "
        r"its reaction, its products absent, does not change with it: .* That step is a row of its "
        r"own, `mRNA is degraded`: join a row of Rep acting on mRNA to it instead\."
    )):
        _build([_regulated("s: TF increases mRNA", "written", "TF", ("inhibited", "Rep"))],
               _scheme("IncreaseAmount", "subj_1() >> subj_1() + obj_1() @ ks\n"
                       "obj_1() >> None @ kd*(1 + amount(subj_0)/K) delete_molecules",
                       "ks", "kd", "K"))
    _build([("s: TF increases mRNA", "indra_default"),
            _regulated("d: mRNA is degraded", "written", "mRNA", ("activated", "Rep"))],
           _rate("kd*(1 + subj/K)", "kd", "K", stmt_type="DecreaseAmount"))


@pytest.mark.parametrize(
    "degradation",
    [
        "kd*(1 + amount(subj)/K)",  # b2
        "kd*amount(obj)*(1 + amount(subj)/K)",  # b3: second order in obj, itself
    ],
)
def test_turnover_with_basal_synthesis_is_signed_on_its_degradation(degradation):
    """sweep-55max: basal synthesis makes obj, so obj did not count as the reactant a
    DecreaseAmount removes, and the scheme made nothing (b2), or read as two intermediates meeting
    (b3, where obj meets itself). The statement says obj is what it removes."""
    _build([_regulated("d: mRNA is degraded", "written", "mRNA", ("activated", "X"))],
           _scheme("DecreaseAmount", f"obj() >> None @ {degradation}\nNone >> obj() @ ks",
                   "kd", "ks", "K"))


@pytest.mark.parametrize(
    "stmt_type, row, scheme, derived",
    [
        # The conversion written backwards: X speeds its way back, which is A becoming B.
        ("Conversion", _regulated("c: A -> B", "written", "A", ("activated", "X")),
         "obj_to() | obj_from() @ kr, kf*amount(subj)", {}),
    ],
)
def test_a_reversible_line_is_read_in_its_statements_direction(stmt_type, row, scheme, derived):
    """A `|` line written against its statement's direction was read left to right: signed
    backwards, or refused as not moving the reaction at all."""
    definition = _scheme(stmt_type, scheme, *sorted(set(M._RATE_TOKENS.findall(scheme)) & {
        "ks", "kd", "kf", "kr"}))
    *_, emission = _build([row], definition)
    assert emission.derived == derived


def test_two_names_for_one_regulator_are_one_amount():
    """`amount(subj)` on one step and `amount(subj_0)` on another read the same agent: one amount
    in J, not two read apart, one of which J alone does not move."""
    scheme = _TWO_STEPS.format(kf="kf/(1 + amount(subj)/Ki)", kr="kr",
                               kc="kc/(1 + amount(subj_0)/Ki)")
    _build([_phospho(("inhibited", "I"))],
           _scheme("Phosphorylation", scheme, "kf", "kr", "kc", "Ki"))


#: lucarelli's gexpr13: TF increasing SKI, joined after S2, S3, S4 and S5 acting on TF, read as
#: `subj_0`... `subj_3`, and its rate of synthesis, S2's term spliced in as ``{inhibition}``.
_SKI = _regulated("g: TF increases SKI", "written", "TF", ("inhibited", "S2"), ("activated", "S3"),
                  ("activated", "S4"), ("inhibited", "S5"))
_GEXPR13 = (
    "kd*(1 + a34*amount(subj_1)/(H34 + amount(subj_1)) + "
    "a24*amount(subj_2)/(H24 + amount(subj_2))){inhibition}/"
    "(1 + rho3*amount(subj_3)/(H3 + amount(subj_3)) + "
    "rhoD*(amount(subj_2) + amount(subj_1))/(HD + amount(subj_2) + amount(subj_1)) + rL)"
)


def _gexpr13(inhibition: str) -> dict:
    return _scheme("IncreaseAmount", f"None >> obj_4() @ {_GEXPR13.format(inhibition=inhibition)}"
                   "\nobj_4() >> None @ kd",
                   *"kd a34 a24 rho2 rho3 rhoD rL H2 H3 H24 H34 HD".split())


def test_a_large_rate_is_signed_in_bounded_time():
    """sweep-55max's lucarelli gexpr13 did not return from `written` in 20 minutes: an unused
    placeholder role read as an intermediate, and the linearity test expanded the whole rate in
    it. Now it is signed factor by factor."""
    start = time.monotonic()
    _build([_SKI], _gexpr13("*(1 - rho2*amount(subj_0)/(H2 + amount(subj_0)))"))
    assert time.monotonic() - start < 60


# ------------------------------------------------------------------------------- every type
def _types():
    from petab_mcp.schemes import ABSTRACT

    return sorted({t for t, _ in M.REGISTRY} - ABSTRACT - {"ActiveForm"})


@pytest.mark.parametrize("stmt_type", _types())
def test_every_type_has_a_net_rate_for_a_forward_step_and_its_way_back(stmt_type):
    """review of #128: Activation, Inhibition, Gef, Gap and the self-modifications had no reaction
    in the statement's table, so a scheme of their forward step and a way back read as
    intermediates meeting, an honest activator was refused, and one acting off the statement's
    reaction escaped. Every type a row may use names what it consumes and makes; each builds its
    library entry's forward step, sped by an activator (X's control row of its catalyst, else of
    what it takes, joined before it), with a basal way back."""
    from indra.statements import Agent, Complex, get_statement_by_name

    from petab_mcp.constraints import _subject
    from petab_mcp.schemes import describe, placeholder, role_agents
    from petab_mcp.statements import taken_and_made

    assert any(cls in _REACTIONS for cls in get_statement_by_name(stmt_type).__mro__)
    base = "indra_default" if (stmt_type, "indra_default") in M.REGISTRY else "mass_action"
    forward = describe(stmt_type, base, M.REGISTRY).splitlines()[0]
    sides, rates = forward.split(" @ ")
    before, after = sides.split(" | " if " | " in sides else " >> ")
    rate = rates.split(", ")[0]
    stmt = placeholder(stmt_type)
    # The row joined second: each of its roles, and its `mod`, read by that position.
    roles = sorted({*role_agents(stmt), "mod"}, key=len, reverse=True)
    own = re.compile(rf"\b({'|'.join(roles)})\b")
    scheme = own.sub(r"\1_1", f"{before} >> {after} @ {rate}*amount(subj_0)\n"
                              f"{after} >> {before} @ kback")
    definition = _scheme(f"Activation{JOIN}{stmt_type}", scheme, rate, "kback")
    driven = _subject(stmt) or taken_and_made(stmt)[0][0]
    library = dict(M.REGISTRY)
    library[(definition["statement_type"], "written")] = M.written(definition, library)
    rows = [(Activation(Agent("X"), Agent(driven.name)), "written", "x", None, "x+r"),
            (stmt, "written", "r", None, "x+r")]
    if stmt_type == "Transphosphorylation":  # its enzyme acts on the partner it is bound to
        rows.append((Complex([Agent("enz"), Agent("enz")]), "indra_default", "dimer"))
    model, emissions = M.assemble(rows, {}, library)
    problem_sbml._seed(model, list(model.monomers))
    for i, cp in enumerate(_reactants_in_full(model)):
        import pysb

        amount = pysb.Parameter(f"__given{i}", 1.0, _export=False)
        model.add_component(amount)
        model.add_initial(pysb.Initial(cp, amount, _export=False))
    problem_sbml._expand(model)
    rate_ = regulation.net_rate(model, emissions[1].rules, stmt)
    assert regulation.direction(rate_, "activated_by_0") == 1


def _reactants_in_full(model):
    """Each rule's reactant complexes, every site they leave unstated in its default: what starts,
    so a type whose forward step needs a complex (a transphosphorylation's dimer) fires."""
    import pysb

    seen = {}
    for rule in model.rules:
        for cp in rule.reactant_pattern.complex_patterns:
            if cp is None:
                continue
            full = pysb.ComplexPattern([
                mp.monomer(**{
                    site: mp.monomer.site_states[site][0] if site in mp.monomer.site_states else None
                    for site in mp.monomer.sites
                } | mp.site_conditions)
                for mp in cp.monomer_patterns
            ], None)
            if full.is_concrete():
                seen.setdefault(str(full), full)
    initial = {str(i.pattern) for i in model.initials}
    return [cp for key, cp in seen.items() if key not in initial]


# ------------------------------------------------------------------------------- never a crash
@pytest.mark.parametrize(
    "rows, definition",
    [
        # review of #128, t9: a kinase active only while bound (ANY), its catalysis inhibited.
        ([("l: MEK binds L", "indra_default"), _phospho(("inhibited", "I"))],
         _scheme("Phosphorylation",
                 "enz(sub=None, l=ANY) + sub(enz=None, mod_1='off') | "
                 "enz(sub=1, l=ANY) % sub(enz=1, mod_1='off') @ kf, kr\n"
                 "enz(sub=1, l=ANY) % sub(enz=1, mod_1='off') >> enz(sub=None, l=ANY) + "
                 "sub(enz=None, mod_1='on') @ kc/(1 + amount(subj))", "kf", "kr", "kc")),
        # t10: WILD in a two-step scheme's reactant.
        ([_phospho(("activated", "X"))],
         _scheme("Phosphorylation",
                 "enz(lig=WILD) + sub(mod_1='off') >> enz(lig=WILD) + sub(mod_1='on') @ "
                 "kc*amount(subj)\nsub(mod_1='on') >> sub(mod_1='off') @ kd", "kc", "kd")),
    ],
)
def test_a_pattern_no_placeholder_could_start_is_checked_without_a_crash(rows, definition):
    """review of #128: `ANY` and `WILD` made a placeholder's start not concrete, and the check
    crashed with PySB's "Pattern not concrete". Each input reads as implied."""
    assert _build(rows, definition)[-1].derived == {}


def test_a_bug_reading_the_net_rate_is_recorded_as_a_failure(monkeypatch):
    """review of #127: a bug of the check read as "no one net rate ... rewrite its rate", a reason
    to weaken the claim. It claims no direction, never a crash, is counted, and says it is the
    server's."""
    from petab_mcp.operations import regulator_warning

    def broken(*_):
        raise ZeroDivisionError("a bug")

    monkeypatch.setattr(regulation, "net_rate", broken)
    record = _record([_phospho(("inhibited", "I"))], _rate("k/(1 + subj)", "k"))
    signed, failed, _ = regulation.resign(record, _Problem([_parameter("x0_p_k", 1e-3, 1e3)]))
    assert failed == ["p"] and signed["regulator_check_failures"] == 1
    assert signed["rows"][-1]["emission"]["derived"] == {"inhibited_by_0": "modulated_by"}
    said = regulator_warning(signed, None, (), failed)
    assert said == ("`p`: the server failed checking its regulators (a bug of its own, logged), so "
                    "they claim no direction until a later edit checks them; its mechanism needs no "
                    "change for this.")


def test_the_one_reaction_test_reads_names_apart():
    """review of #128: three points at which every name moved together read `exp(a - b)` as one
    value, so two reactions at unrelated rates passed as one."""
    a, b = sympy.symbols("a b", positive=True)
    assert not regulation._constant(sympy.exp(a), sympy.exp(b))
    assert regulation._constant(2 * a + 2 * b, a + b)
    # A piecewise branch where both are 0 says nothing against it.
    t = sympy.Symbol("time", nonnegative=True)
    switched = sympy.Piecewise((0, t < a), (b, True))
    assert regulation._constant(-switched, switched)


# ------------------------------------------------------------------------------- the prover
_FUZZ_NAMES = ["k", "K", "a", "n", "H", "rho", "t1"]


def _fuzz_rate(draw, depth=0) -> str:
    """A random rate over two regulators, a handful of positive names and `time` (the review of
    #128's fuzzer, 4,800 rates of which found no direction proven wrongly)."""
    if depth > 3 or draw.random() < 0.25:
        c = draw.random()
        if c < 0.35:
            return draw.choice(["inhibited_by", "inhibited_by", "activated_by"])
        if c < 0.8:
            return draw.choice(_FUZZ_NAMES)
        return "time" if c < 0.9 else draw.choice(["2", "0.5", "3"])
    a, b, c = _fuzz_rate(draw, depth + 1), _fuzz_rate(draw, depth + 1), draw.random()
    if c < 0.25:
        return f"({a} + {b})"
    if c < 0.38:
        return f"({a} - {b})"
    if c < 0.58:
        return f"{a}*{b}"
    if c < 0.73:
        return f"{a}/({b})"
    if c < 0.80:
        return f"({a})^{draw.choice(['2', '3', 'n', '0.5', '-1', 'a'])}"
    if c < 0.85:
        return f"exp({a})" if draw.random() < 0.5 else f"exp(-{a})"
    if c < 0.89:
        return f"log({a})"
    if c < 0.92:
        return f"sqrt({a})"
    return f"piecewise({a}, time < t1, {b})"


def _assumed(expr: sympy.Expr) -> sympy.Expr:
    """``expr`` with each of its names signed: a regulator's amount never negative and possibly 0
    (no drug), every other name positive."""
    return expr.xreplace({
        s: sympy.Symbol(s.name, nonnegative=True) if REGULATOR_NAME.fullmatch(s.name)
        else sympy.Symbol(s.name, positive=True)
        for s in expr.free_symbols
    })


def test_a_proven_direction_holds_at_every_point_of_random_rates():
    """No direction :func:`mechanisms._direction` proves for a rate is contradicted by the rate's
    own slope at points across its names' ranges, regulators and `time` 0 among them."""
    import random

    import numpy as np

    draw, generator = random.Random(0), np.random.default_rng(0)
    checked = 0
    for _ in range(400):
        text = _fuzz_rate(draw)
        try:
            rate = _assumed(M.parse_rate(text))
        except MechanismError:
            continue
        for name in ("inhibited_by", "activated_by"):
            symbol = sympy.Symbol(name, nonnegative=True)
            if symbol not in rate.free_symbols:
                continue
            proven = M._direction(rate, symbol)
            if proven not in (1, -1, 0):
                continue
            symbols = sorted(rate.free_symbols, key=str)
            slope = sympy.lambdify(symbols, sympy.diff(rate, symbol), "numpy")
            value = sympy.lambdify(symbols, rate, "numpy")
            columns = []
            for s in symbols:
                values = 10 ** generator.uniform(-3, 3, 2000)
                if not s.is_positive:
                    values[:100] = 0.0
                columns.append(values)
            with np.errstate(all="ignore"):
                d = np.asarray(slope(*columns), dtype=complex) * np.ones(2000)
                v = np.asarray(value(*[c.astype(complex) for c in columns]), dtype=complex) * np.ones(2000)
            real = (np.isfinite(d) & np.isfinite(v) & (np.abs(d.imag) < 1e-12 * np.maximum(1, np.abs(d.real)))
                    & (np.abs(v.imag) < 1e-12 * np.maximum(1, np.abs(v.real))))
            d = d.real[real]
            against = (d < -1e-9) if proven == 1 else (d > 1e-9) if proven == -1 else (np.abs(d) > 1e-9)
            assert not against.any(), f"{text}: {name} proven {proven}"
            checked += 1
    assert checked > 50


# ------------------------------------------------------------------------------- one amount each
@pytest.mark.parametrize(
    "regulators, rate, implied, derived",
    [
        # rewrite t6: one agent inhibiting and activating is one input, of no direction, and its one
        # amount moves J both ways, so none is shown.
        ((("inhibited", "X"), ("activated", "X")), "k*K/(K + subj_0)*(1 + subj_1/Ka)",
         {"modulated_by": ["X"]}, {}),
        # rewrite t6: one agent twice, a bell.
        ((("inhibited", "X"), ("activated", "X")), "k*subj_0/(K + subj_1)^2",
         {"modulated_by": ["X"]}, {}),
        # prover alias: two names of the one agent, (1 + D)/(1 + 2D) falls.
        ((("inhibited", "D"),), "k*(1 + subj_0)/(1 + 2*subj)", {"inhibited_by": ["D"]}, {}),
    ],
)
def test_one_agent_is_one_amount_however_it_is_named(regulators, rate, implied, derived):
    names = sorted({"k", "K", "Ka"} & set(M._RATE_TOKENS.findall(rate)))
    *_, emission = _build([_regulated("r: A becomes B", "written", "A", *regulators)], _rate(
        rate, *names, stmt_type="PopulationTransition", based_on="mass_action"))
    assert {k: [a["name"] for a in v] for k, v in emission.implied.items()} == implied
    assert emission.derived == derived


def test_overlapping_patterns_of_one_agent_claim_no_direction():
    """review of #128, b_overlap: D phosphorylated and D in all its forms share a species, so
    neither moves J alone, whatever either rate does on its own."""
    *_, emission = _build(
        [("k: K phosphorylates D at S10", "indra_default"),
         _regulated("r: A becomes B", "two", "A", ("activated", "D{pS10}"), ("inhibited", "D"))],
        _rate("k*(1 + subj_0)/(1 + 2*subj_1)", "k", stmt_type="PopulationTransition",
              based_on="mass_action") | {"policy": "two"},
    )
    assert {k: [x["name"] for x in v] for k, v in emission.implied.items()} == {
        "activated_by": ["D"], "inhibited_by": ["D"]}
    assert emission.derived == {"activated_by_0": "modulated_by", "inhibited_by_0": "modulated_by"}


def test_a_large_rate_signs_each_input_in_bounded_time():
    """gexpr13's four inputs each get their sign, factor by factor, in bounded time; one the rate
    does not provably move one way is unsigned."""
    unsigned = {"activated_by_0": "modulated_by", "activated_by_1": "modulated_by"}
    for inhibition, derived in [
        # 1 - rho2*X/(H2 + X) turns negative for rho2 > 1, and J with it: no input of it is given a
        # direction.
        ("*(1 - rho2*amount(subj_0)/(H2 + amount(subj_0)))",
         unsigned | {"inhibited_by_0": "modulated_by", "inhibited_by_1": "modulated_by"}),
        # Kept positive, J falls with S2 and S5, each only in the denominator; S3 and S4, in the
        # numerator and the denominator both, are unsigned.
        ("/(1 + rho2*amount(subj_0)/(H2 + amount(subj_0)))", unsigned),
    ]:
        start = time.monotonic()
        *_, emission = _build([_SKI], _gexpr13(inhibition))
        assert time.monotonic() - start < 60
        assert emission.derived == derived


# ------------------------------------------------------------------------------- a version's bounds
def _record(rows, *definitions) -> dict:
    """``rows`` built, as a version's statements record keeps them."""
    from dataclasses import asdict

    parsed, emissions = _built(rows, *definitions)
    return {"rows": [{"prefix": row["prefix"], "statement": row["statement"],
                      "emission": asdict(e)} for row, e in zip(parsed, emissions)],
            "bindings": {row.get("joint") or row["prefix"]: binding_of(row) for row in parsed}}


class _Problem:
    """A problem's tables and its model's values (``values``), as :func:`regulation.bounded`
    reads them."""

    def __init__(self, parameters: list[dict], conditions=None, times=None, values=None):
        import pandas as pd

        self.parameter_df = pd.DataFrame(parameters).set_index("parameterId")
        self.condition_df = pd.DataFrame(conditions) if conditions else None
        self.measurement_df = pd.DataFrame({"time": times, "experimentId": ""}) if times else None
        self.experiment_df = None
        self.model = _Model(values or {})


class _Model:
    """A problem's model, as :func:`regulation.bounded` reads a condition input's own value."""

    def __init__(self, values: dict[str, float]):
        self.values = values

    def get_parameter_value(self, pid: str) -> float:
        return self.values[pid]


def _conv(binding: str, kind: str = "activated", agent: str = "C") -> tuple:
    """A becoming B under ``binding``, joined after ``agent``'s control row of A: its rate reads the
    input as `subj`, its constants minted as `x0_conv_<name>`."""
    return _regulated("conv: A becomes B", binding, "A", (kind, agent))


def _parameter(pid, low, high, estimate=1, nominal=1.0, scale="lin"):
    return {"parameterId": pid, "lowerBound": low, "upperBound": high, "nominalValue": nominal,
            "estimate": estimate, "parameterScale": scale}


@pytest.mark.parametrize(
    "a, derived",
    [
        (_parameter("x0_conv_a", 0.0, 10.0), {}),  # never negative: activates
        (_parameter("x0_conv_a", 1e-3, 10.0, scale="log10"), {}),
        # Always negative: J falls with C, and below 0 past C = 1/|a|, so no direction.
        (_parameter("x0_conv_a", -10.0, -1e-3), {"activated_by_0": "modulated_by"}),
        (_parameter("x0_conv_a", -1.0, 1.0), {"activated_by_0": "modulated_by"}),  # either sign
        (_parameter("x0_conv_a", -1.0, 1.0, estimate=0, nominal=-0.5),
         {"activated_by_0": "modulated_by"}),
    ],
)
def test_a_regulator_is_signed_on_its_versions_bounds(a, derived):
    """review of #128: every name but a regulator was taken positive, so `k*(1 + a*C)` read
    `activated by C` whatever `a`'s bounds; a fit that drives `a` negative inverts the claim. The
    version's own table decides: a fixed parameter by its value, an estimated one by its bounds."""
    record = _record([_conv("lin")],
                     _rate("k*(1 + a*subj)", "k", "a", stmt_type="PopulationTransition",
                           based_on="mass_action") | {"policy": "lin"})
    problem = _Problem([_parameter("x0_conv_k", 1e-3, 1e3, scale="log10"), a])
    signed, failed, _ = regulation.resign(record, problem)
    assert failed == []
    assert signed["rows"][-1]["emission"]["derived"] == derived


def test_a_condition_input_and_time_are_signed_on_their_ranges():
    """A condition input ranges over the values its conditions set and the model's own, `time`
    over the problem's experiments: `k*(1 + (dose - 1)*C)` activates for doses of at least 1, not
    for 0.5."""
    definition = _rate("k*(1 + d*subj)", "k", "d", stmt_type="PopulationTransition",
                       based_on="mass_action") | {"policy": "dosed"}
    record = _record([_conv('dosed d="dose - 1"')], definition)
    for doses, derived in (([1.0, 2.0, 4.0], {}), ([0.5, 2.0], {"activated_by_0": "modulated_by"})):
        problem = _Problem(
            [_parameter("x0_conv_k", 1e-3, 1e3, scale="log10")],
            [{"conditionId": f"c{i}", "targetId": "dose", "targetValue": d} for i, d in enumerate(doses)],
            times=[0.0, 10.0], values={"dose": 1.0},
        )
        signed, _, _ = regulation.resign(record, problem)
        assert signed["rows"][-1]["emission"]["derived"] == derived


def test_a_stored_net_rate_reads_back_as_it_was_built():
    record = _record([_phospho(("inhibited", "I"))],
                     _scheme("Phosphorylation", _TWO_STEPS.format(kf="kf", kr="kr", kc="kc" + _SLOWED),
                             "kf", "kr", "kc", "Ki"))
    rate = regulation.restored(record["rows"][-1]["emission"]["rate"])
    assert regulation.direction(rate, "inhibited_by_0") == -1
    assert set(rate.parameters.values()) == {"x0_p_kf", "x0_p_kr", "x0_p_kc", "x0_p_Ki"}


def test_a_net_rate_that_does_not_read_back_claims_no_direction_and_is_counted():
    """A sign that breaks is no crash: the regulator is recorded as modulated, the row counted."""
    record = _record([_conv("inh", "inhibited")],
                     _rate("k*K/(K + subj)", "k", "K", stmt_type="PopulationTransition",
                           based_on="mass_action") | {"policy": "inh"})
    readable = record["rows"][-1]["emission"]["rate"]["J"]
    record["rows"][-1]["emission"]["rate"]["J"] = "p0*("
    signed, failed, _ = regulation.resign(record, _Problem([_parameter("x0_conv_k", 1e-3, 1e3)]))
    assert failed == ["conv"]
    assert signed["rows"][-1]["emission"]["derived"] == {"inhibited_by_0": "modulated_by"}
    assert signed["regulator_check_failures"] == 1
    # The count is the version's own: signed again cleanly, it is gone.
    signed["rows"][-1]["emission"]["rate"]["J"] = readable
    again, failed, _ = regulation.resign(signed, _Problem([_parameter("x0_conv_k", 1e-3, 1e3)]))
    assert failed == [] and "regulator_check_failures" not in again
    assert again["rows"][-1]["emission"]["derived"] == {}


def test_a_row_built_before_its_net_rate_was_kept_keeps_its_kinds():
    """review of #128: a record from before this PR has no stored net rate, and its first
    parameters-only commit after a resume downgraded every signed claim to modulated, telling the
    agent to rewrite rates nothing had read. Such a row keeps what it had, and is named as
    unsigned."""
    record = _record([_conv("inh", "inhibited")],
                     _rate("k*K/(K + subj)", "k", "K", stmt_type="PopulationTransition",
                           based_on="mass_action") | {"policy": "inh"})
    record["rows"][-1]["emission"]["rate"] = {}
    record["rows"][-1]["emission"]["derived"] = {"inhibited_by_0": "activated_by"}  # as it was
    signed, failed, unsigned = regulation.resign(
        record, _Problem([_parameter("x0_conv_k", 1e-3, 1e3)]))
    assert (failed, unsigned) == ([], ["conv"])
    assert signed["rows"][-1]["emission"]["derived"] == {"inhibited_by_0": "activated_by"}
    from petab_mcp.operations import regulator_warning

    assert "`conv`: built before regulators were signed on a version's bounds, so they keep the " \
           "kinds they had" in regulator_warning(signed, record, unsigned)


def test_a_condition_input_is_signed_on_its_conditions_whatever_a_parameter_row_says():
    """review of #128: with `dose` both fixed at 2 in the parameter table and set to 0.5 by a
    condition, the table won, and `k*(1 + (dose - 1)*C)` read `activated by C` though condition
    c0 inhibits. PEtab forbids the overlap; the conditions win anyway."""
    definition = _rate("k*(1 + d*subj)", "k", "d", stmt_type="PopulationTransition",
                       based_on="mass_action") | {"policy": "dosed"}
    record = _record([_conv('dosed d="dose - 1"')], definition)
    problem = _Problem(
        [_parameter("x0_conv_k", 1e-3, 1e3, scale="log10"),
         _parameter("dose", 2.0, 2.0, estimate=0, nominal=2.0)],
        [{"conditionId": f"c{i}", "targetId": "dose", "targetValue": d} for i, d in enumerate((0.5, 2.0))],
    )
    signed, _, _ = regulation.resign(record, problem)
    assert signed["rows"][-1]["emission"]["derived"] == {"activated_by_0": "modulated_by"}


def test_the_warning_says_why_a_row_has_no_net_rate_and_when_a_kind_is_back():
    """review of #128: a row of two reactions was told, as a sneyd-like rate is, that its rate
    cannot be shown to move one way and to rewrite it; and a bound edit that brought back the kind
    implied said nothing."""
    from petab_mcp.operations import regulator_warning

    # I held only bound, read by no rate, in a scheme of two reactions: nothing shows its way.
    branched = _scheme("Phosphorylation",
                       "subj(enz=None) + enz(subj=None) | subj(enz=1) % enz(subj=1) @ kon, koff\n"
                       "enz(subj=None) + sub(mod_1='off') >> enz(subj=None) + sub(mod_1='on') @ kc\n"
                       "enz(subj=None) + sub(mod_1='off') >> enz(subj=None) @ kd",
                       "kon", "koff", "kc", "kd")
    record = _record([_phospho(("inhibited", "I"))], branched)
    said = regulator_warning(record, None)
    assert said.startswith("`p`: folding `x0` into its rate implies `inhibited by I`, but its "
                           "mechanism has no one net rate to show a direction on (it changes ")
    assert "two reactions, with no one net rate), so it reads as `modulated by I`" in said
    assert "a mechanism with no one net rate (two reactions, say) is one statement for each" in said
    signed = _record([_conv("lin")],
                     _rate("k*(1 + a*subj)", "k", "a", stmt_type="PopulationTransition",
                           based_on="mass_action") | {"policy": "lin"})
    earlier = json.loads(json.dumps(signed))
    earlier["rows"][-1]["emission"]["derived"] = {"activated_by_0": "modulated_by"}
    assert regulator_warning(signed, earlier) == (
        "`conv`: its rate shows `activated by C` again, as folding `x0` into its rate implies it.")


@pytest.mark.parametrize("b, derived", [("-2", {}), ("2", {"inhibited_by_0": "activated_by"})])
def test_a_pinned_constant_is_signed_as_its_value(b, derived):
    """review of #128, a_e2e_pin: `k*exp(b*C)` with `b=-2` was signed with `b` positive, so a
    correct `inhibited by C` was recorded as `activated by C`. The row's binding is its value."""
    *_, emission = _build([_conv(f"loglin b={b}", "inhibited")],
                          _rate("k*exp(b*subj)", "k", "b", stmt_type="PopulationTransition",
                                based_on="mass_action") | {"policy": "loglin"})
    assert emission.derived == derived


def test_a_regulator_of_synthesis_is_a_synthesis_rows_not_a_degradations():
    """review of #128, netrate #1: a DecreaseAmount's J counted synthesis, so X speeding
    `None >> obj` read as an inhibitor of degradation, though the degradation flux rises with X.
    Its way back is silent as a product's is, and X drives the synthesis row, its subject, which
    builds; the mirror of c1."""
    for scheme in ("obj() >> None @ kd\nNone >> obj() @ ks*(1 + amount(subj)/K)",
                   "None | obj() @ ks*(1 + amount(subj)/K), kd"):
        with pytest.raises(MechanismError, match=(
            r"reads `activated by X` only in `None >> mRNA`, mRNA's synthesis, .* That step is a "
            r"row of its own, `X increases mRNA`\. Or rewrite"
        )):
            _build([_regulated("d: mRNA is degraded", "written", "mRNA", ("activated", "X"))],
                   _scheme("DecreaseAmount", scheme, "kd", "ks", "K"))
    _build([("d: mRNA is degraded", "indra_default"), ("s: X increases mRNA", "indra_default")])


@pytest.mark.parametrize("scheme", [
    "obj_from() + obj_to() >> obj_to() + obj_to() @ ka*amount(subj)",
])
def test_a_product_that_makes_itself_is_refused_alike_alone_or_beside_a_basal_step(scheme):
    """review of #128, netrate #4: with its products absent an autocatalytic step does not run,
    so J does not change with what speeds it, alone (J is 0) or beside a basal step; the two read
    alike. Whether products are held at 0 is the user's call to make."""
    with pytest.raises(MechanismError, match=r"reads `activated by X` only in `A \+ B >> B \+ B`"):
        _build([_regulated("c: A -> B", "written", "A", ("activated", "X"))],
               _scheme("Conversion", scheme, *sorted({"ka", "kb"} & set(M._RATE_TOKENS.findall(scheme)))))


def test_a_rate_of_several_steps_is_signed_through_their_coefficients():
    """review of #128, netrate #8: three saturating regulators on the catalytic step of two made J
    too large to sign whole, though the one-step twin signs all three. Signed by the chain rule
    through each step's coefficient, on J over the coefficients (King and Altman's form)."""
    factor = ("*(1 + a*amount(subj_0)/(Ha + amount(subj_0)))"
              "/(1 + r*amount(subj_1)/(Hi + amount(subj_1)))")
    *_, emission = _build([_phospho(("activated", "A"), ("inhibited", "I"))], _scheme(
        "Phosphorylation", _at(_TWO_STEPS.format(kf="kf", kr="kr", kc="kc" + factor), 2),
        "kf", "kr", "kc", "a", "r", "Ha", "Hi"))
    assert emission.derived == {}


@pytest.mark.parametrize("row, on", [("c: A + E -> B + E", "A"), ("c: L + R -> L + R{pS10}", "R")])
def test_an_agent_a_reaction_gives_back_as_it_was_is_a_catalyst(row, on):
    """review of #128 (second pass), t_catalyst: every agent a conversion gives was a product,
    so the `E` of `A + E -> B + E` was held at 0, J was 0 and the row refused as needing the
    product. E is given back as it was: a catalyst, its amount held, and J = k*X*A*E."""
    scheme = _scheme("Conversion", "obj_from_0_1() + obj_from_1_1() >> obj_to_0_1() + "
                     "obj_to_1_1() @ k*amount(subj)", "k")
    *_, emission = _build([_regulated(row, "written", on, ("activated", "X"))], scheme)
    assert emission.derived == {}
    *_, emission = _build([_regulated(row, "written", on, ("inhibited", "X"))], scheme)
    assert emission.derived == {"inhibited_by_0": "activated_by"}


def _w(stmt_type: str, policy: str) -> dict:
    return {"statement_type": stmt_type, "policy": policy, "rate": "k/(1 + subj/K)",
            "parameters": ["k", "K"]}


def _flipped(rows: list) -> list:
    """``rows``, each control row an activation where it was an inhibition."""
    return [(tuple(r.replace(" inhibits ", " activates ") for r in row)
             if isinstance(row, tuple) else row, binding) for row, binding in rows]


@pytest.mark.parametrize(
    "rows, definition",
    [
        ([("m1: MEK phosphorylates ERK at Y187", "indra_default"),
          _regulated("p: MEK phosphorylates ERK at T185", "w", "ERK", ("inhibited", "U"))],
         _w("Phosphorylation", "w")),
        ([("m1: MEK phosphorylates ERK at Y187", "indra_default"),
          _regulated("p: MEK phosphorylates ERK at T185", "written", "ERK", ("inhibited", "U"))],
         _scheme("Phosphorylation", _TWO_STEPS.format(kf="kf", kr="kr", kc="kc" + _SLOWED),
                 "kf", "kr", "kc", "Ki")),
        ([("b: ERK binds DUSP", "indra_default"),
          _regulated("p: MEK phosphorylates ERK at T185", "w", "ERK", ("inhibited", "U"))],
         _w("Phosphorylation", "w")),
        ([("k: K phosphorylates A at S10", "indra_default"),
          _regulated("c: A -> B", "w", "A", ("inhibited", "U"))], _w("Conversion", "w")),
        ([("k: K phosphorylates A at S10", "indra_default"),
          _regulated("d: A is degraded", "w", "A", ("inhibited", "U"))], _w("DecreaseAmount", "w")),
        ([("k: K phosphorylates A at S10", "indra_default"),
          ("k2: K phosphorylates A at Y20", "indra_default"),
          _regulated("d: P dephosphorylates A at S10", "w", "A", ("inhibited", "U"))],
         _w("Dephosphorylation", "w")),
    ],
)
def test_an_agent_in_states_other_rows_give_is_one_lump(rows, definition):
    """review of #127, blocking 2: each species of a product (ERK at T185 with Y187 either way,
    bound to DUSP or not) read as a reaction of its own, so every signed regulator of an agent
    another row gives a site or a partner had no one net rate, so claimed no direction."""
    assert _build(rows, definition)[-1].derived == {}
    assert _build(_flipped(rows), definition)[-1].derived == {"activated_by_0": "inhibited_by"}


def test_a_long_chain_of_enzyme_forms_is_signed_by_the_chain_rule():
    """review of #127: an inhibitor of the catalytic step, past twelve reversible forms of the
    enzyme, was not shown. J over its steps' coefficients is of degree one in each, as in every
    network of single steps, and is signed so."""
    n = 13
    last = f"c{n - 1}"
    lines = [f"enz(c='c{i}', sub=None) | enz(c='c{i + 1}', sub=None) @ ka{i}, kb{i}"
             for i in range(n - 1)]
    lines.append(_TWO_STEPS.format(kf="kf", kr="kr", kc="kc" + _SLOWED)
                 .replace("enz(sub=", f"enz(c='{last}', sub="))
    names = [f"k{x}{i}" for x in "ab" for i in range(n - 1)]
    scheme = _scheme("Phosphorylation", "\n".join(lines), *names, "kf", "kr", "kc", "Ki")
    *_, emission = _build([_phospho(("inhibited", "I"))], scheme)
    assert emission.derived == {}


_SITES = ["Y1068", "Y1173", "Y992", "Y1045"]


def test_forms_apart_only_in_sites_the_row_never_reads_are_one():
    """review of #128 (second pass), t_sites: EGFR with four sites other rows set made 32 enzyme
    forms of one two-step row, past the bound, so `inhibited by I` had no J; its flux falls with I.
    Forms that differ only in sites the row's rules, rates and statement never read are lumped:
    two forms, as written."""
    rows = [(f"k{i}: SRC phosphorylates EGFR at {site}", "indra_default")
            for i, site in enumerate(_SITES)]
    scheme = _scheme("Phosphorylation", _TWO_STEPS.format(kf="kf", kr="kr", kc="kc" + _SLOWED),
                     "kf", "kr", "kc", "Ki")
    rows.append(_regulated("p: EGFR phosphorylates PLCG at Y783", "written", "PLCG",
                           ("inhibited", "I")))
    assert _build(rows, scheme)[-1].derived == {}
    assert _build(_flipped(rows), scheme)[-1].derived == {"activated_by_0": "inhibited_by"}
    # A row that reads a site keeps it apart: EGFR phosphorylated at Y1068 is a regulator's.
    read = {**scheme, "scheme": scheme["scheme"].replace("enz(sub=", "enz(Y1068='u', sub=")}
    assert _build(rows, read)[-1].derived == {}


def test_a_tiny_net_rate_is_no_zero():
    """review of #128 (second pass), t_vanish: eight enzyme forms, four inhibitors on every step,
    put J near 1e-14 at the zero test's points, below its absolute 1e-9, so the row "made nothing
    from its reactants alone". Zero is now relative to the terms J sums."""
    slowed = "".join(f"/(1 + amount(subj_{j})/Ki{j})" for j in range(4))
    sped = "".join(f"*(1 + amount(subj_{j})/Ki{j})" for j in range(4))
    lines = [f"enz(c='c{i}', sub=None) | enz(c='c{i + 1}', sub=None) @ ka{i}{slowed}, kb{i}{sped}"
             for i in range(7)]
    lines.append(_TWO_STEPS.format(kf="kf", kr="kr", kc="kc" + slowed)
                 .replace("enz(sub=", "enz(c='c7', sub="))
    names = [f"k{x}{i}" for x in "ab" for i in range(7)]
    _build([_phospho(*(("inhibited", f"I{j}") for j in range(4)))],
           _scheme("Phosphorylation", _at("\n".join(lines), 4), *names, "kf", "kr", "kc",
                   *(f"Ki{j}" for j in range(4))))
    a, b = sympy.symbols("a b", positive=True)
    assert not M._vanishes(1e-20 * a * b / (1 + a))
    assert M._vanishes(sympy.exp(sympy.log(a + 1)) - a - 1 + 0 * b)


@pytest.mark.parametrize("times, refused", [((0.0, 10.0), False), ((-5.0, 10.0), True)])
def test_time_ranges_over_the_problems_experiments(times, refused):
    """review of #128 (second pass), e2e_time: `time` was never negative, though an experiment may
    start at -5. `k*C*time/(tau + time)` moves with C as `time` does: activated from 0 on, not
    shown where time can be negative."""
    rate = _rate("k*subj*time/(tau + time)", "k", "tau", stmt_type="PopulationTransition",
                 based_on="mass_action")
    # As deep in a long run: sympy's cache cleared, a copied model's `time` was a new symbol that
    # BioNetGen's export refused (CI on 28d1d26).
    sympy.core.cache.clear_cache()
    *_, emission = _build([_conv("written")], rate, times=times)
    assert emission.derived == ({"activated_by_0": "modulated_by"} if refused else {})


def test_a_binding_keeps_its_comparison():
    """review of #128 (second pass): `g="piecewise(0, ko > 0, 1)"` raised a TypeError out of
    `bind`, a parameter being positive to sympy from its seeded value, which also decided the
    comparison where it did not raise. The comparison stays as written."""
    ko = pysb.Parameter("ko", 1.0, _export=False)
    kept = M.over(sympy.sympify("piecewise(2, ko > 0, 1)", locals={
        "ko": sympy.Symbol("ko"), "piecewise": M._RATE_FUNCTIONS["piecewise"]}), {"ko": ko})
    assert kept.atoms(sympy.core.relational.Relational) and ko in kept.free_symbols
    _build([_conv('written g="piecewise(2, ko > 0, 1)"')],
           _rate("k*(1 + g*subj)", "k", "g", stmt_type="PopulationTransition",
                 based_on="mass_action"))


def _fixed(pid: str, value: float) -> _Problem:
    return _Problem([_parameter("x0_conv_k", 1e-3, 1e3, scale="log10"),
                     _parameter(pid, value, value, estimate=0, nominal=value)])


def test_a_gate_a_condition_turns_on_is_no_refusal():
    """#138, t_gate: J's parameters were positive, and the copy of the model J is read on was
    built again evaluated, so `ko > 0` was decided. A C that `g="piecewise(0, ko > 0, 1)"` lets
    act only where a condition sets ko to 0 was refused as acting on no rate. J keeps the gate,
    and a version's conditions decide it."""
    rows = [_conv('written g="piecewise(0, ko > 0, 1)"')]
    definition = _rate("k*(1 + g*subj)", "k", "g", stmt_type="PopulationTransition",
                       based_on="mass_action")
    *_, emission = _build(rows, definition)
    assert emission.derived == {}
    assert {"parameter": "ko", "nonnegative": True} in emission.rate["names"].values()
    knocked_out = _Problem([_parameter("x0_conv_k", 1e-3, 1e3, scale="log10")],
                           [{"conditionId": f"c{v}", "targetId": "ko", "targetValue": v}
                            for v in (0.0, 1.0)], values={"ko": 1.0})
    assert _signed(rows, definition, knocked_out)["derived"] == {}
    # Never knocked out, J does not change with C.
    assert _signed(rows, definition, _fixed("ko", 1.0))["derived"] == {
        "activated_by_0": "modulated_by"}


def test_a_rates_own_gate_keeps_both_branches():
    """#138, t_gate: `piecewise(0, g <= 0, 1)` in a written rate read as 1, its g <= 0 branch
    gone from J."""
    rows = [_conv("gated")]
    definition = _rate("k*subj*piecewise(0, g <= 0, 1)", "k", "g",
                       stmt_type="PopulationTransition", based_on="mass_action") | {"policy": "gated"}
    *_, emission = _build(rows, definition)
    assert emission.derived == {}
    assert _signed(rows, definition, _fixed("x0_conv_g", 1.0))["derived"] == {}
    assert _signed(rows, definition, _fixed("x0_conv_g", 0.0))["derived"] == {
        "activated_by_0": "modulated_by"}


def test_a_gate_that_turns_the_direction_is_not_decided_on_a_sign_assumed():
    """#138: a derivative builds a `piecewise` again, which decided `ko > 0` on `ko` positive,
    signing `activated by C` on one branch. Each branch is signed, on the version's value where it
    has one."""
    rows = [_conv("gated")]
    definition = _rate("k*piecewise(subj, ko > 0, 1/(1 + subj))", "k", "ko",
                       stmt_type="PopulationTransition", based_on="mass_action") | {"policy": "gated"}
    *_, emission = _build(rows, definition)
    assert emission.derived == {"activated_by_0": "modulated_by"}
    assert _signed(rows, definition, _fixed("x0_conv_ko", 1.0))["derived"] == {}
    assert _signed(rows, definition, _fixed("x0_conv_ko", 0.0))["derived"] == {
        "activated_by_0": "inhibited_by"}


# ------------------------------------------------------------------------------- second review
def _signed(rows, definition, problem) -> dict:
    record = _record(rows, definition)
    signed, failed, _ = regulation.resign(record, problem)
    assert failed == []
    return signed["rows"][-1]["emission"]


def test_a_condition_input_is_signed_on_the_models_own_value_too():
    """review of #128 (second pass), e2e_dose: `dose` set to 2 by the only condition was signed
    over {2}, so `k*(1 + (dose - 1)*C)` read `activated by C`; the model's own 0.1 holds wherever
    no period sets it (a pre-equilibration with no condition, a measurement in no experiment),
    and there J falls with C."""
    dosed = _rate("k*(1 + d*subj)", "k", "d", stmt_type="PopulationTransition",
                  based_on="mass_action") | {"policy": "dosed"}
    rows = [_conv('dosed d="dose - 1"')]
    for default, derived in ((0.1, {"activated_by_0": "modulated_by"}), (3.0, {})):
        problem = _Problem([_parameter("x0_conv_k", 1e-3, 1e3, scale="log10")],
                           [{"conditionId": "c1", "targetId": "dose", "targetValue": 2.0}],
                           [0.0, 10.0], values={"dose": default})
        assert _signed(rows, dosed, problem)["derived"] == derived


def test_time_is_signed_over_the_problems_experiments():
    """review of #128 (second pass), e2e_time: `time` ran from 0 to the last measurement, though
    an experiment starting at -5 reads `k*C*time/(tau + time)` at negative times."""
    onset = _rate("k*subj*time/(tau + time)", "k", "tau", stmt_type="PopulationTransition",
                  based_on="mass_action") | {"policy": "onset"}
    rows = [_conv("onset")]
    table = [_parameter("x0_conv_k", 1e-3, 1e3, scale="log10"),
             _parameter("x0_conv_tau", 1.0, 10.0)]
    assert _signed(rows, onset, _Problem(table, times=[0.0, 10.0]))["derived"] == {}
    early = _Problem(table, times=[-4.0, 10.0])
    early.experiment_df = pd.DataFrame({"experimentId": ["e1"], "time": [-5.0],
                                        "conditionId": [None]})
    early.measurement_df["experimentId"] = "e1"
    assert _signed(rows, onset, early)["derived"] == {"activated_by_0": "modulated_by"}


@pytest.mark.parametrize("rate, binding, table", [
    ("k*(1 - e)*subj", "", [_parameter("x0_conv_e", 0.0, 1.0)]),
    ("k*(1 + a*subj)", ' a="x - y"',
     [_parameter("x", 2.0, 10.0), _parameter("y", 0.0, 1.0)]),
])
def test_a_bounded_parameter_keeps_both_ends(rate, binding, table):
    """review of #128 (second pass), b1_fraction: a bounded parameter was its lower bound plus a
    name never negative, with no upper end, so `1 - e` over `e` in [0, 1] and `x - y` over x in
    [2, 10], y in [0, 1] were of either sign."""
    names = sorted({"k", "e", "a"} & set(M._RATE_TOKENS.findall(rate)))
    definition = _rate(rate, *names, stmt_type="PopulationTransition",
                       based_on="mass_action") | {"policy": "lin"}
    problem = _Problem([_parameter("x0_conv_k", 1e-3, 1e3, scale="log10"), *table])
    assert _signed([_conv(f"lin{binding}")], definition, problem)["derived"] == {}


#: TF making G, and G's degradation, each sped by M, read as ``{m}``.
_TURNOVER = ("{tf}() >> {tf}() + {g}() @ ks*(1 + amount({m})/K)\n"
             "{g}() >> None @ kd*(1 + amount({m})/K) delete_molecules")
#: TF increasing G joined after M's rows of TF, by the kind they imply, and the names of TF, G and
#: M: M activating TF, or phosphorylating it at one site and dephosphorylating it at another, two
#: ways that disagree.
_TURNED = {
    "activated_by": (_regulated("g: TF increases G", "written", "TF", ("activated", "M")),
                     {"tf": "subj_1", "g": "obj_1", "m": "subj_0"}),
    "modulated_by": ((("a: M phosphorylates TF at S1", "b: M dephosphorylates TF at S2",
                       "g: TF increases G"), "written"),
                     {"tf": "subj_2", "g": "obj_2", "m": "enz_0"}),
}


@pytest.mark.parametrize("kind", ["modulated_by", "activated_by"])
def test_a_regulator_also_taking_the_product_away_is_not_signed_up(kind):
    """review of #128 (second pass), sweep case33/gexpr5: M speeds both the synthesis and the
    product's degradation; J, its product absent, rises with M, but the product's steady state
    falls. A `modulated by M` is not signed up; one implied with a direction keeps J's, and both
    record the step."""
    row, names = _TURNED[kind]
    turnover = _TURNOVER.format(**names)
    *_, emission = _build([row], _scheme("IncreaseAmount", turnover, "ks", "kd", "K"))
    assert emission.derived == {}
    assert emission.rate["consumes"] == {f"{kind}_0": ["`G >> None`"]}
    # Synthesis alone reads it: signed up.
    alone = turnover.replace(f"kd*(1 + amount({names['m']})/K)", "kd")
    *_, emission = _build([row], _scheme("IncreaseAmount", alone, "ks", "kd", "K"))
    upgraded = {"modulated_by_0": "activated_by"} if kind == "modulated_by" else {}
    assert emission.derived == upgraded
    assert "consumes" not in emission.rate


@pytest.mark.parametrize("rate", ["k*(subj - 1)", "k/(subj - 1)"])
def test_a_rate_that_can_go_negative_or_pass_a_pole_is_not_signed(rate):
    """review of #128 (second pass), sweep multi108: J rose with M2 on each side of a pole, and was
    signed so, though J(M2=0.5) = -2 and J(1.5) = +2. A J not shown never negative and finite
    claims no direction."""
    definition = _rate(rate, "k", stmt_type="PopulationTransition", based_on="mass_action")
    *_, emission = _build([_conv("written", agent="M")], definition)
    assert emission.derived == {"activated_by_0": "modulated_by"}
    assert emission.rate["ill_posed"]


@pytest.mark.parametrize("rate, well_posed", [
    ("k*(1 - exp(-x/K))", True),
    ("k*(2 - exp(-x/K))", True),
    ("k - k*exp(-x/K)", True),
    ("k0 + k*(1 - exp(-x/K))", True),
    ("k*(1 - exp(-1/(K + x)))", True),
    ("k*(1 - exp(-x/K))*exp(-K)", True),
    ("k*(1 - 2*exp(-x/K))", False),
    ("k*(1 - exp(x/K))", False),
    ("k*(1 - exp(K - x))", False),
    ("k*(exp(-x/K) - 1)", False),
    ("k*(1 - exp(-x/K) - exp(-1/K))", False),
    ("k/(1 - exp(-x/K))", False),
])
def test_an_exp_of_a_never_positive_argument_is_read_as_at_most_1(rate, well_posed):
    """PEtab-MCP#145: `k*(1 - exp(-X/K))`, a negative term in a sum never negative, read as a
    rate that can go negative, so its regulator was `modulated_by`. Each near miss can go negative
    or pass a pole."""
    names = {n: sympy.Symbol(n, positive=True) for n in ("k", "k0", "K")}
    value = sympy.sympify(rate, locals=names | {"x": sympy.Symbol("x", nonnegative=True)})
    assert regulation._well_posed(value) is well_posed


def test_the_warning_names_a_negative_rate_law_and_a_step_taking_the_product_away():
    """review of #128 (second pass): each of the two goes to the agent, the step by name."""
    from petab_mcp.operations import regulator_warning

    record = _record([_conv("neg", agent="M")],
                     _rate("k*(subj - 1)", "k", stmt_type="PopulationTransition",
                           based_on="mass_action") | {"policy": "neg"})
    said = regulator_warning(record, None)
    assert said.startswith("`conv`: its rate law can go negative, or pass a pole, for values of "
                           "its names within their ranges")
    assert "(`activated by M` reads as `modulated by M`)" in said
    assert "`k/(1 + X/K)`, not `k*(1 - X)`" in said
    row, names = _TURNED["modulated_by"]
    record = _record([row], _scheme("IncreaseAmount", _TURNOVER.format(**names), "ks", "kd", "K"))
    assert regulator_warning(record, None) == (
        "`g`: `modulated by M` also acts on `G >> None`, a step that takes the product away, which "
        "the reaction's rate (the product absent) does not see, so what it does to the product's "
        "amount is not shown: it stays `modulated by`."
    )
    assert regulator_warning(record, record) is None  # said once, for the row new or changed


@pytest.mark.parametrize("kind, shown, how", [
    ("activated_by", "inhibited_by", r"never rises as D rises.*so it rises as the input rises"),
    ("inhibited_by", "activated_by", r"never falls as D rises.*so it falls as the input rises"),
])
def test_a_reversed_chain_is_told_which_way_its_rate_must_move(kind, shown, how):
    from petab_mcp.operations import refuse_reversed_chains

    record = {"rows": [{"prefix": "p", "emission": {
        "implied": {kind: [{"name": "D"}]}, "folded": ["x"], "derived": {f"{kind}_0": shown}}}]}
    with pytest.raises(MechanismError, match=how):
        refuse_reversed_chains(record)


# ------------------------------------------------------------------- chains: third fuzz round
def _rate_of(stmt_type: str, rate: str, *parameters: str, **more) -> dict:
    return {"statement_type": stmt_type, "policy": "fold", "rate": rate,
            "parameters": list(parameters), **more}


def _end(emissions):
    return next(e for e in emissions if e.joint and e.prefix == e.joint[-1])


def _kinds(emission) -> dict:
    return {k: [a["name"] for a in v] for k, v in emission.implied.items()}


_PHOS = _rate_of("Phosphorylation", "k", "k")


@pytest.mark.parametrize(
    "rows, rule",
    [
        # A step changing a molecule of the name the next row takes keeps what else it takes and
        # makes.
        (["r1: A + Y -> A{pS1}", "r2: A{pS1} -> B"], "A() + Y() >> B()"),
        (["r1: F -> F{pS1} + D", "r2: F{pS1} is degraded"], "F() >> D()"),
        # The catalyst a step takes and gives back stands once on each side.
        (["r1: A + E -> S + E", "r2: S -> P by E"], "E() + A() >> E() + P()"),
    ],
)
def test_a_composite_keeps_what_its_steps_take_and_make(rows, rule):
    types = JOIN.join(_row(r)["statement"]["type"] for r in rows)
    library = _library([_rate_of(types, "k", "k")])
    parsed = bound_rows(rows, {JOIN.join(_row(r)["prefix"] for r in rows): "fold"}, library)
    stmts = stmts_from_json([with_defaults(r["statement"]) for r in parsed])
    model, _ = M.assemble([(s, "fold", r["prefix"], None, r["joint"])
                           for s, r in zip(stmts, parsed)], {}, library)
    assert [str(r.rule_expression) for r in model.rules] == [rule]


_EGF_EGFR = [{"type": "Complex", "members": [{"name": "EGF"}, {"name": "EGFR"}]},
             {"type": "Phosphorylation", "enz": {"name": "EGFR", "bound_conditions": [
                 {"agent": {"name": "EGF"}, "is_bound": True}]}, "sub": {"name": "SHC"},
              "residue": "Y", "position": "317"}]


def test_a_seed_or_a_source_of_the_ligand_a_folded_binding_reads_builds():
    """EGF seeded, or produced, is free EGF: not the complex the binding folds away."""
    _chain(_EGF_EGFR, "k*members_0_0", seeds=[("EGF", Agent("EGF"), 1.0)])
    _chain(_EGF_EGFR, "k*members_0_0", lone=({"type": "IncreaseAmount", "obj": {"name": "EGF"}},))


def test_a_seed_of_a_catalyst_its_own_rate_reads_is_its_amount():
    """A, read by the rate, is seeded, though it starts in the form the phosphatase step folds."""
    _chain([{"type": "Dephosphorylation", "enz": {"name": "D"}, "sub": {"name": "A"},
             "residue": "S", "position": "1"},
            {"type": "Phosphorylation", "enz": {"name": "A"}, "sub": {"name": "S"},
             "residue": "S", "position": "1"}], "k*enz_0*enz_1", seeds=[("A", Agent("A"), 1.0)])


_STEP_Y = "subj_1() + obj_1(activity='inactive') >> subj_1() + obj_1(activity='active') @ ka"
_REAC_R = "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc"


def test_the_reversed_sign_advice_names_the_role_the_input_is_read_by():
    from petab_mcp.operations import refuse_reversed_chains

    record = {"rows": [
        {"prefix": "u", "emission": {"roles": {"gap": "U", "ras": "E"}}},
        {"prefix": "p", "emission": {"joint": ["u", "p"], "folded": ["u"],
                                     "implied": {"inhibited_by": [{"name": "U"}]},
                                     "derived": {"inhibited_by_0": "activated_by"}}}]}
    with pytest.raises(MechanismError, match=r"`k/\(1 \+ gap_0/K\)`, in a scheme `amount\(gap_0\)`"):
        refuse_reversed_chains(record)


def test_a_synthesis_from_nothing_reading_an_agent_it_does_not_name_is_told_to_name_its_subject():
    with pytest.raises(MechanismError, match=r"no subject or reactant a row could drive: give it "
                                             r"the subject that makes mRNA \(`TF increases mRNA`\)"):
        _build([("t: mRNA is produced", "written")],
               _scheme("IncreaseAmount", "None >> obj() @ k/(1+amount(Rep()))", "k"))


def test_a_step_making_nothing_the_next_row_takes_suggests_a_control_row():
    """AKT phosphorylating FOXO leaves FOXO{pT24}; the move takes FOXO{-pT24}: where AKT keeps
    FOXO out of the nucleus, that is `AKT inhibits FOXO`."""
    with pytest.raises(MechanismError, match=r"row 'a' uses up `FOXO\{-pT24.*`, which row 'm' "
                                             r"takes.*say so in a control row \(`AKT inhibits "
                                             r"FOXO`\)"):
        _build([(("a: AKT phosphorylates FOXO at T24",
                  "m: FOXO{-pT24} moves from cytoplasm to nucleus"), "fold")],
               _rate_of("Translocation", "k/(1+enz_0/K)", "k", "K"))


# ------------------------------------------------------------------- chains: fourth fuzz round


def test_a_seed_of_what_a_chain_composes_away_is_refused_though_the_rate_reads_it():
    """S, made by C -> S and moved to the nucleus in one step, starts nowhere: the rate reading it
    reads the form the chain folds away, not a catalyst folded out of the rule."""
    with pytest.raises(MechanismError, match=r"folds `S\{@cytoplasm\}` away .* but seed 'S' "
                                             r"starts it"):
        _chain([{"type": "Conversion", "obj_from": [{"name": "C"}], "obj_to": [{"name": "S"}]},
                {"type": "Translocation", "agent": {"name": "S"}, "from_location": "cytoplasm",
                 "to_location": "nucleus"}], "k*obj_to_0_0", seeds=[("S", Agent("S"), 1.0)])


def test_a_joint_scheme_may_write_a_folded_rows_subject_as_the_reactions_catalyst():
    """RAF in ERK's rule, MEK left out as a rate folds it: RAF is an input, held as a molecule."""
    end = _build([(("r: RAF phosphorylates MEK at S218", "p: MEK phosphorylates ERK at T185"),
                   "joint")],
                 _scheme("Phosphorylation", "enz_0() + sub_1(mod_1='off') >> enz_0() + "
                                            "sub_1(mod_1='on') @ kc", "kc", policy="joint"))[-1]
    assert _kinds(end) == {"activated_by": ["RAF"]}


def test_act_on_a_gef_or_gaps_target_is_its_gtpbound():
    """A scheme's `act` on a GEF's `ras` turns gtpbound, the state the GEF claims."""
    end = _build([("g: D is a GEF for N", "written")],
                 _scheme("Gef", "gef() + ras(act='inactive') >> gef() + ras(act='active') @ k",
                         "k"))[-1]
    assert end.rules


# -------------------------------------------------------------------- chains: fifth fuzz round


def test_a_composite_keeps_what_its_step_requires_of_the_molecule():
    """ERK must be pY187 for MEK's T185 step: the composite takes ERK{pY187}, which nothing forms."""
    with pytest.raises(ModelUpdateError, match=r"never fire"):
        _build([(("c1: MEK phosphorylates ERK{pY187} at T185", "c2: ERK{pT185} is degraded"),
                 "fold")], _rate_of("DecreaseAmount", "k", "k"))


def test_a_folded_transphosphorylation_changes_its_partner():
    """EGFR's transphosphorylation of ERBB2 changes ERBB2: refused for the dimer nothing forms,
    not as a row that changes nothing."""
    with pytest.raises((MechanismError, ModelUpdateError)) as refused:
        _chain([{"type": "Transphosphorylation", "enz": {"name": "EGFR", "bound_conditions": [
                    {"agent": {"name": "ERBB2"}, "is_bound": True}]},
                 "residue": "Y", "position": "877"},
                {"type": "Phosphorylation", "enz": {"name": "ERBB2", "mods": [
                    {"mod_type": "phosphorylation", "residue": "Y", "position": "877",
                     "is_modified": True}]}, "sub": {"name": "S"}, "residue": "S", "position": "1"}],
               "k")
    assert "changes nothing" not in str(refused.value)


# ------------------------------------------------------------------- chains: sixth review round


def test_a_joint_scheme_binds_a_drug_to_the_enzyme_of_the_step_its_row_drives():
    """The step's subject is held at its conserved total, the forms the drug binds it in solved:
    D bound to K lowers J as K's free amount falls."""
    end = _build([(("x: D inhibits K", "y: K phosphorylates S at S1", "r: S{pS1} -> T by E"),
                   "joint")], _scheme(
        "Conversion",
        "subj_0(enz_1=None) + enz_1(subj_0=None) | subj_0(enz_1=1) % enz_1(subj_0=1) @ kon, koff\n"
        "enz_1(subj_0=None) + sub_1(mod_1='off') >> enz_1(subj_0=None) + sub_1(mod_1='on') @ ky\n"
        "subj_2() + obj_from_0_2() >> subj_2() + obj_to_0_2() @ kr",
        "kon", "koff", "ky", "kr", policy="joint"))[-1]
    assert (end.derived, [(r["agent"], r["way"]) for r in end.rate["coefficients"]]) == (
        {}, [("K", 1)])


_RAF_STEP = "enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ kf\n"


def test_a_joint_scheme_step_feeding_the_form_its_row_drives_builds():
    """RAF's step makes MEK{pS218}, which ERK's rule takes; a phosphatase's step takes it away."""
    _build([(("r1: RAF phosphorylates MEK at S218", "r2: MEK{pS218} phosphorylates ERK at T185"),
             "joint")], _scheme("Phosphorylation", _RAF_STEP + "enz_1() + sub_1(mod_1='off') >> "
                                "enz_1() + sub_1(mod_1='on') @ kc", "kf", "kc", policy="joint"))
    _build([(("r1: PP dephosphorylates MEK at S218", "r0: RAF phosphorylates MEK at S218",
              "r2: MEK{pS218} phosphorylates ERK at T185"), "joint")],
           _scheme("Phosphorylation",
                   "enz_0() + sub_0(mod_0='on') >> enz_0() + sub_0(mod_0='off') @ kd\n"
                   "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kf\n"
                   "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc",
                   "kd", "kf", "kc", policy="joint"))


# ------------------------------------------------------------------ chains: seventh review round


def test_a_modulator_also_read_taking_the_product_away_stays_unsigned_without_a_net_rate():
    *_, end = _build([_MODULATED], _scheme(
        "Phosphorylation",
        "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc*amount(enz_0)\n"
        "sub_2(mod_2='on') >> None @ kx*amount(enz_0)\n"
        "enz_2() + sub_2(mod_2='off') >> enz_2() @ kd", "kc", "kx", "kd"))
    assert end.derived == {}


def test_a_chain_through_a_mutant_composes():
    mut = [{"residue_from": "V", "position": "600", "residue_to": "E"}]
    end = _end(_chain([
        {"type": "Phosphorylation", "enz": {"name": "K"}, "sub": {"name": "A", "mutations": mut},
         "residue": "S", "position": "1"},
        {"type": "DecreaseAmount", "obj": {"name": "A", "mutations": mut, "mods": [
            {"mod_type": "phosphorylation", "residue": "S", "position": "1", "is_modified": True}]}}],
        "k*enz_0", seeds=[("A0", Agent("A", mutations=[MutCondition("600", "V", "E")]), 1.0)]))
    assert _kinds(end) == {"activated_by": ["K"]}


def test_a_folded_form_another_bindings_rule_makes_is_refused():
    """Round seven: another binding was read by its rows alone, so a scheme rule of its own making
    `MEK{pS218}`, which `a+p` folds away, went unseen."""
    steps = ("enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ k0\n"
             "enz_1(mod_0='on') + sub_1(mod_1='off') >> enz_1(mod_0='on') + sub_1(mod_1='on') @ k1")
    rows = [(("a: RAF phosphorylates MEK at S218", "p: MEK phosphorylates ERK at T185"), "fold"),
            (("s1: RSK phosphorylates X at S1", "s2: X phosphorylates MEK at S222"), "two")]
    rate = _rate_of("Phosphorylation", "k*enz_0", "k")
    _build(rows, rate, _scheme("Phosphorylation", steps, "k0", "k1", policy="two"))
    with pytest.raises(MechanismError, match=r"folds `MEK\{pS218\}` away .* but binding "
                                             r"'s1\+s2' makes or acts on it"):
        _build(rows, rate, _scheme("Phosphorylation",
                                   steps + "\nsub_1(S218='u') >> sub_1(S218='p') @ kx",
                                   "k0", "k1", "kx", policy="two"))


# ------------------------------------------------------------------- chains: eighth review round
_RAF_MEK_ERK = ("r1: RAF phosphorylates MEK at S218", "r2: MEK{pS218} phosphorylates ERK at T185")
_STEP_0 = "enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ ka"


_EGFR_ON = ("y: L activates EGFR", "indra_default")
_EGF_ON = "subj_1() + obj_1(activity='inactive') >> subj_1() + obj_1(activity='active') @ ka"


def _joint_scheme(stmt_type: str, scheme: str, *parameters: str) -> dict:
    return _scheme(stmt_type, scheme, *parameters, policy="joint")


def test_a_gate_over_a_bound_expression_keeps_both_branches():
    """A comparison over a binding's expression (`g="2*ko"`): written out by `subs`, as
    :meth:`pysb.Expression.expand_expr` does, `2*ko > 0` was decided on ko positive, and C read
    on no rate."""
    *_, emission = _build([_conv('written g="2*ko"')], _rate(
        "k*(1 + piecewise(0, g > 0, 1)*subj)", "k", "g", stmt_type="PopulationTransition",
        based_on="mass_action"))
    assert emission.derived == {}


def test_a_removal_without_a_net_rate_is_signed_on_the_reactions_making_it():
    """Round eight: the written path read only what a claim makes, so a removal was never signed:
    a degradation sped by K, which the chain says inhibits, is recorded as K activating it."""
    *_, end = _build([(("r1: K is produced", "r2: K inhibits E", "r3: E decreases L"), "joint")],
                     _joint_scheme("DecreaseAmount", "None >> obj_0() @ k0\n"
                                   "subj_2() + obj_2() >> subj_2() @ k2*amount(subj_1)", "k0", "k2"))
    assert end.derived == {"inhibited_by_0": "activated_by"}


def test_a_chain_reaction_is_signed_again_on_a_versions_bounds():
    """A reading of a chain's reactions (`refuse_against_chain`) is kept and signed again on each
    version's bounds, as J is: `k*exp(-a*S)` falls with the S inhibiting E while `a` is positive,
    and a bound making it negative is refused at the commit."""
    from petab_mcp.operations import refuse_reversed_chains

    record = _record([(("x: S inhibits E", "r: E phosphorylates S at Y1"), "fold")],
                     _rate_of("Phosphorylation", "k*exp(-a*sub)", "k", "a"))
    refuse_reversed_chains(regulation.resign(record, _Problem([_parameter("x_r_a", 1e-3, 1.0)]))[0])
    signed, failed, _ = regulation.resign(record, _Problem([_parameter("x_r_a", -1.0, -0.01)]))
    assert failed == []
    with pytest.raises(MechanismError, match=r"by row 'x', S lowers the reaction of row 'r', but "
                                             r"the rate of rule 'x_r_r0' rises as S rises"):
        refuse_reversed_chains(signed)


def test_a_chain_reaction_whose_sign_cannot_be_shown_is_said():
    from petab_mcp.operations import regulator_warning

    record = _record([(("x: S inhibits E", "r: E phosphorylates S at Y1"), "fold")],
                     _rate_of("Phosphorylation", "k*sub/(K + sub^2)", "k", "K"))
    signed, _, _ = regulation.resign(record, _Problem([_parameter("x_r_K", 1e-3, 1e3)]))
    assert "the rate of rule 'x_r_r0' cannot be shown to move one way as S rises" in (
        regulator_warning(signed, None))


# ------------------------------------------------------------------- chains: ninth review round
_X_R1_R2 = ("x: D inhibits K", "r1: K phosphorylates M at S1", "r2: M{pS1} phosphorylates E at T1")
_MM_STEP_0 = ("enz_0(sub_0=None) + sub_0(mod_0='off', enz_0=None) | "
              "enz_0(sub_0=1) % sub_0(mod_0='off', enz_0=1) @ kf, kr\n"
              "enz_0(sub_0=1) % sub_0(mod_0='on', enz_0=1) >> "
              "enz_0(sub_0=None) + sub_0(mod_0='on', enz_0=None) @ ku\n")


def test_a_scheme_holds_a_bond_to_a_partner_of_the_molecules_own_name():
    """`EGFR{!EGFR}` written alone in a scheme stays bound: its partner is not in the complex."""
    seen = {}
    assemble = M.assemble

    def kept(*args, **kwargs):
        model, emissions = assemble(*args, **kwargs)
        seen["rule"] = str(model.rules["p_r0"].rule_expression)  # before the reduction
        return model, emissions

    problem_sbml.M.assemble = kept
    try:
        _build([("d: EGFR binds EGFR", "indra_default"),
                ("p: EGFR{!EGFR} phosphorylates S at Y1", "written")],
               _scheme("Phosphorylation", "enz() + sub(mod='off') >> enz() + sub(mod='on') @ k", "k"))
    finally:
        problem_sbml.M.assemble = assemble
    assert "EGFR(egfr=ANY)" in seen["rule"]


def test_an_unreached_catalyst_read_by_amount_is_seeded_as_a_seed_of_it_is():
    """A catalyst folded out and read is that amount in whatever form, seeded or not."""
    _build([(("r1: P dephosphorylates K at S1", "r2: K phosphorylates S at Y1"), "fold"),
            ("l1: A becomes K{pS1}", "mass_action"), ("l2: K becomes A", "mass_action")],
           _rate_of("Phosphorylation", "k*enz_1/(1+enz_0)", "k"))


def test_a_reading_whose_sign_cannot_be_shown_is_said_once():
    """Two reactions of one rule (S free and bound) say it once, and not again for a row the edit
    left as it was."""
    from petab_mcp.operations import regulator_warning

    rows = [(("x: S inhibits E", "r: E phosphorylates S at Y1"), "fold")]
    definition = _rate_of("Phosphorylation", "k*sub/(K + sub^2)", "k", "K")
    problem = _Problem([_parameter("x_r_K", 1e-3, 1e3)])
    before = regulation.resign(_record(rows, definition), problem)[0]
    after = regulation.resign(_record([*rows, ("b: S binds X", "indra_default")], definition),
                              problem)[0]
    assert regulator_warning(after, None).count("cannot be shown") == 1
    assert regulator_warning(after, before) is None


def test_an_input_driving_a_step_is_signed_on_that_step():
    """Round nine: in a chain whose steps feed the last row (Wnt, GSK3, then BCAT{pS33}
    degraded), the last row's net rate holds the step's product at its amount and so cannot see
    what drives the step: the input is signed on the step's reading instead."""
    end = _end(_build([(("x: WNT inhibits GSK3", "r1: GSK3 phosphorylates BCAT at S33",
                        "r2: BCAT{pS33} is degraded"), "joint"), ("l1: BCAT is produced",
                                                                   "indra_default")],
                     _joint_scheme("DecreaseAmount", "enz_1() + sub_1(mod_1='off') >> enz_1() + "
                                   "sub_1(mod_1='on') @ kp/(1 + amount(subj_0)/K)\n"
                                   "sub_1(mod_1='on') >> sub_1(mod_1='off') @ kq\nobj_2() >> None @ kd",
                                   "kp", "K", "kq", "kd")))
    assert _kinds(end) == {"inhibited_by": ["WNT"]} and end.derived == {}


def test_a_removal_of_a_form_a_folded_row_makes_is_signed_on_the_reaction_built():
    """Round nine: `X{activity:on} is degraded` after `U activates X` builds `X() >> None`, but
    its claim read the active form, which never exists, so U went unsigned: it is read as built."""
    rows = [(("x: U activates X", "r2: X{activity:on} is degraded"), "fold")]
    assert _end(_build(rows, _rate_of("DecreaseAmount", "k*subj_0/(K + subj_0)", "k", "K"))
                ).derived == {}
    assert _end(_build(rows, _rate_of("DecreaseAmount", "k/(1 + subj_0/K)", "k", "K"))
                ).derived == {"activated_by_0": "inhibited_by"}


def test_an_input_the_net_rate_reads_without_a_shown_way_is_not_signed_on_its_steps():
    """Round ten: WNT read in the degradation itself, rising then falling, beside its step
    reading: the net rate shows no way, so the step reading does not sign it."""
    end = _end(_build([(("x: WNT inhibits GSK3", "r1: GSK3 phosphorylates BCAT at S33",
                        "r2: BCAT{pS33} is degraded"), "joint"), ("l1: BCAT is produced",
                                                                   "indra_default")],
                     _joint_scheme("DecreaseAmount", "enz_1() + sub_1(mod_1='off') >> enz_1() + "
                                   "sub_1(mod_1='on') @ kp/(1 + amount(subj_0)/K)\n"
                                   "sub_1(mod_1='on') >> sub_1(mod_1='off') @ kq\nobj_2() >> None "
                                   "@ kd*amount(subj_0)/(1 + amount(subj_0)^2)",
                                   "kp", "K", "kq", "kd")))
    assert end.derived == {"inhibited_by_0": "modulated_by"}


# ------------------------------------------------------------------ chains: tenth fuzz round
_STEP_BACK_0 = _STEP_0 + "\nsub_0(mod_0='on') >> sub_0(mod_0='off') @ kd\n"
_OKA_PP2A = (("x: OKA inhibits PP2A", "y: PP2A dephosphorylates MEK at S218",
              "p: RAF phosphorylates MEK at S218"), "joint")
_OKA_STEP = ("subj_0() + obj_0(activity='active') >> subj_0() + obj_0(activity='inactive') @ kx\n"
             "obj_0(activity='inactive') >> obj_0(activity='active') @ kxb\n")
_EGF_EGFR_ROWS = ("r1: EGF binds EGFR", "r2: EGFR{!EGF} phosphorylates SHC at Y317")
_EGF_BINDS = ("members_0_0(members_1_0=None) + members_1_0(members_0_0=None) | "
              "members_0_0(members_1_0=1) % members_1_0(members_0_0=1) @ kf, kr\n")


def test_a_net_rate_is_of_its_own_reaction_not_another_steps_product():
    """Round ten: a turnover emptying the last row's catalyst left its net rate still, and J fell
    back to what an earlier step makes (T active), signing T as that step does. The chain then
    has no net rate to show T's effect on (K decays for good): B is claimed nothing."""
    end = _end(_build([(("a: B activates T", "b: T{activity:on} ubiquitinates K at K5",
                         "c: K phosphorylates P at S1"), "joint")], _joint_scheme(
        "Phosphorylation", "subj_0() + obj_0(activity='inactive') >> subj_0() + "
        "obj_0(activity='active') @ k0\nenz_2() + sub_2(mod_2='off') >> enz_2() + "
        "sub_2(mod_2='on') @ k2/(1 + amount(enz_1))\nenz_2() >> None @ kd", "k0", "k2", "kd")))
    assert (_kinds(end), end.derived) == ({}, {})  # T a step makes: the chain's own, no input
    assert {(r["agent"], r["way"]) for r in end.rate["coefficients"]} == {("B", None)}


def test_a_transphosphorylation_without_its_bond_is_told_to_write_it():
    from petab_mcp.statements import problems

    assert problems(notation.parse("u: U transphosphorylates at Y6")["statement"]) == [
        "a transphosphorylation phosphorylates the partner its enzyme is bound to: write the bond "
        "(`U{!U} transphosphorylates`, a dimer)"]


# ------------------------------------------------------------ chains: J over the whole chain


# ------------------------------------------------------------- chains: eleventh fuzz round
_S1_STEP = "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ ka"


# ------------------------------------------------------------- chains: twelfth fuzz round
_RAF_MEK_ERK_RSK = ("a: RAF phosphorylates MEK at S218", "b: MEK{pS218} phosphorylates ERK at T185",
                    "c: ERK{pT185} phosphorylates RSK at S380")
_CASCADE_STEPS = ("sub_0(mod_0='on') >> sub_0(mod_0='off') @ kd0*amount(enz_0)^2*(1 + "
                  "amount(enz_2)/Kf)\nenz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') "
                  "@ kc1\nsub_1(mod_1='on') >> sub_1(mod_1='off') @ kd1\nenz_2() + "
                  "sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc2")


def test_a_chain_with_no_net_rate_claims_nothing_and_says_so():
    """Round twelve: with ERK{pT185} feeding back on MEK's phosphatase, the chain's net rate has no
    closed form, and RAF and MEK were signed on their own steps, which hold each way back absent:
    a total effect against the chain built. Nothing is claimed now, and the warning says why."""
    from petab_mcp.operations import regulator_warning

    record = _record([(_RAF_MEK_ERK_RSK, "joint")], _joint_scheme(
        "Phosphorylation", f"{_STEP_0}\n{_CASCADE_STEPS}", "ka", "kd0", "Kf", "kc1", "kd1", "kc2"))
    readings = record["rows"][-1]["emission"]["rate"]["coefficients"]
    assert {(r["agent"], r["way"]) for r in readings} == {("RAF", None), ("MEK", None)}
    assert "but the chain has no one net rate to show it on" in regulator_warning(record, None)


def test_a_synthesis_then_its_removal_is_refused_in_a_scheme_as_in_a_rate():
    """Round twelve: `TF increases X` then `X is degraded` composed into nothing on the scheme
    path, as the rate path refuses."""
    with pytest.raises(MechanismError, match=r"its rows undo each other"):
        _build([(("s: TF increases X", "d: X is degraded"), "joint")], _joint_scheme(
            "DecreaseAmount", "subj_0() >> subj_0() + obj_0() @ ks\nobj_1() >> None @ kd/(1 + "
            "amount(subj_0))", "ks", "kd"))


def test_a_cascades_sign_holds_on_bounds_within_those_it_was_shown_over():
    """Round twelve: D inhibiting RAF of RAF -> MEK -> ERK -> RSK was shown at build, but each name
    written out on its log bounds lost sympy the proof, and the version warned it unshown."""
    record = _record([(("x: D inhibits RAF", *_RAF_MEK_ERK_RSK), "joint")], _joint_scheme(
        "Phosphorylation", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ "
        "ka/(1 + amount(subj_0)/Ki)\nsub_1(mod_1='on') >> sub_1(mod_1='off') @ kd1\nenz_2() + "
        "sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc2\nsub_2(mod_2='on') >> "
        "sub_2(mod_2='off') @ kd2\nenz_3() + sub_3(mod_3='off') >> enz_3() + sub_3(mod_3='on') @ "
        "kc3", "ka", "Ki", "kd1", "kc2", "kd2", "kc3"))
    problem = _Problem([_parameter(f"x_a_b_c_{n}", 1e-3, 1e2, scale="log10")
                        for n in ("ka", "Ki", "kd1", "kc2", "kd2", "kc3")])
    signed, _, _ = regulation.resign(record, problem)
    assert signed["rows"][-1]["emission"]["derived"] == {}


# ----------------------------------------------------------- chains: twelfth round's review
_SUBJECTLESS = ("y: D inhibits A", "r0: A becomes B", "r1: B is degraded")


# ------------------------------------------------------------------ chains: thirteenth fuzz round
_STEP_1 = "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kc"
_TF_TURNOVER = ("subj_0() + obj_0(activity='inactive') >> subj_0() + obj_0(activity='active') @ ka\n"
                "subj_1() >> subj_1() + obj_1() @ ks\nobj_1() >> None @ kd")


# ------------------------------------------------------------- chains: what the fuzz rounds found
_FOXO = [("l: AKT phosphorylates FOXO at T24", "indra_default")]


def _joint(rows, scheme, parameters) -> tuple:
    """``rows`` joined under one written ``scheme``: the rows and definitions :func:`_build` takes."""
    end = _row(rows[-1])["statement"]["type"]
    return [(tuple(rows), "joint")], [_scheme(end, scheme, *parameters, policy="joint")]


@pytest.mark.parametrize("rows, definitions, error, match", [
    # a_chain_is_refused_where_round_three_found_it_unfaithful
    *[(rows, definition if isinstance(definition, list) else [definition], MechanismError, match) for rows,definition,match in [
            # ...and in its start form, no other row may change it.
            ([(("x: Drug inhibits E", "p: E{-pS9} phosphorylates A at S1"), "fold"),
              ("r: K phosphorylates E at S9", "indra_default")],
             _rate_of("Phosphorylation", "k/(1+subj)", "k"),
             r"folds `E\{-pS9\}` out of its reaction, read nowhere, .* but row 'r' makes, changes or "
             r"takes it away"),
            # A piecewise rate rising with an inhibitor the reaction takes, on both sides of its switch.
            ([(("x: A inhibits E", "r: E phosphorylates A at S1"), "fold")],
             _rate_of("Phosphorylation", "piecewise(k*sub, sub < K, 2*k*sub)", "k", "K"),
             r"by row 'x', A lowers the reaction of row 'r', but the rate of rule 'x_r_r0' rises as A "
             r"rises, beside what mass action does"),
            # The mechanism a chain is based on refusing its last row is named as the binding's.
            ([(("r: RAF phosphorylates MEK at S218", "p: MEK phosphorylates ERK at T185"), "fold")],
             _rate_of("Phosphorylation", "k*enz_0", "k", based_on="basal"),
             r"binding 'r\+p': its mechanism is based on 'basal', which refuses the reaction of row "
             r"'p'.*Base it on an entry"),
        ]],
    # a_joint_scheme_is_refused_where_round_three_found_it_unfaithful
    *[(*_joint(rows, scheme, parameters), MechanismError, match) for rows,scheme,parameters,match in [
            # C's step slower as C rises: C would activate E.
            (_ON_OFF, "obj_0(activity='active') >> obj_0(activity='inactive') @ ki/(1+amount(subj_0))"
                      f"\n{_STEP_Y}\n{_REAC_R}", ("ki", "ka", "kc"),
             r"by row 'x', C lowers the reaction of row 'r', but the chain's net rate rises as C "
             r"rises"),
        ]],
    # a_joint_scheme_taking_what_its_folded_rows_make_never_fires
    *[(*_joint(rows, scheme, parameters), ModelUpdateError, match) for rows,scheme,parameters,match in [
            # A scheme composes nothing: B, which folded r1 makes and r2 takes, is formed nowhere.
            (("r1: A -> B by U", "r2: B -> C"), "obj_from_0_1() >> obj_to_0_1() @ k*amount(subj_0)",
             ("k",), r"rows \['r2'\] build rules that never fire \(nothing forms r2: B\(\)\)"),
            # A rule taking what a folded row makes, which no rule makes.
            (("r1: C increases D", "r2: D decreases A"),
             "subj_1() + obj_1() >> subj_1() @ k1/(1+amount(subj_0)/Ki0)", ("k1", "Ki0"),
             r"rows \['r2'\] build rules that never fire \(nothing forms r2: D\(\)\)"),
            (("r: RAF phosphorylates MEK at S218", "p: MEK{pS218} phosphorylates ERK at T185"),
             "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kc*amount(enz_0)",
             ("kc",), r"rows \['p'\] build rules that never fire \(nothing forms p: MEK\(S218='p'\)\)"),
        ]],
    # a_chain_is_refused_where_round_four_found_it_unfaithful
    *[(rows, definitions, MechanismError, match) for rows,definitions,match in [
            # A composed step's product drives no row of its own: it is formed nowhere, so the
            # row it drives leaves no trace.
            ([(("r1: G6P becomes F6P", "r2: F6P activates PFK", "r3: F6P -> FBP by PFK"), "fold")],
             [_rate_of("Conversion", "k", "k")],
             r"row 'r2' folds into the rate of row 'r3' with nothing carrying its effect"),
            # A rate reading what the chain composes away reads nothing.
            ([(("r1: A -> B{-pS1}", "r2: B is phosphorylated at S1"), "fold")],
             [_rate_of("Phosphorylation", "k*obj_to_0_0", "k", based_on="basal")],
             r"its rate reads `amount\(B\(S1=\('u', WILD\)\)\)`, but nothing in the model forms it"),
        ]],
    # a_chain_is_refused_where_round_five_found_it_unfaithful
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # A composed step's catalyst in a form the reaction does not have.
            ([(("r0: E{pS5} phosphorylates A at S2", "r2: A{pS2} -> B by E"), "fold")],
             _rate_of("Conversion", "k", "k"),
             r"E\{pS5\}, which a row before the last drives its reaction with, is in that reaction in "
             r"another form"),
            # A control row's subject the reaction takes, carried only by its read.
            ([(("x: K activates A", "y: A inhibits E", "r: A -> B by E"), "fold")],
             _rate_of("Conversion", "k*subj_0", "k"),
             r"row 'y' folds into the rate of row 'r' with nothing carrying its effect"),
            # The last row's own catalyst carries no row changing something else.
            ([(("c1: E phosphorylates X at S1", "c2: X{pS1} activates S", "c3: E phosphorylates S at T2"),
               "fold")], _PHOS, r"rows 'c1', 'c2' fold into the rate of row 'c3' with nothing"),
        ]],
    # a_chain_is_refused_where_round_six_found_it_unfaithful
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # A mutant catalyst folded out unread, or driving a reaction that has the wild type.
            ([(("x: Vemurafenib inhibits BRAF{mut:V600E}",
                "r: BRAF{mut:V600E} phosphorylates MEK at S218"), "fold")],
             _rate_of("Phosphorylation", "k/(1+subj_0)", "k"),
             r"row 'r' asks for `BRAF\{mut:V600E\}`"),
            # A chain ending in a row that changes nothing.
            ([(("a: R autophosphorylates at Y1", "b: R becomes R"), "fold")],
             _rate_of("PopulationTransition", "k", "k", based_on="mass_action"),
             r"row 'b' changes nothing"),
        ]],
    # a_joint_scheme_step_feeds_the_row_it_drives
    *[(*_joint(rows, scheme, parameters), MechanismError, match) for rows,scheme,parameters,match in [
            # A written step whose product the row it drives does not take: RAF drives nothing.
            (("r1: RAF phosphorylates MEK at S218", "r2: MEK phosphorylates ERK at T185"),
             _RAF_STEP + "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kc",
             ("kf", "kc"), r"row 'r1''s step changes MEK, but no rule making row 'r2''s claim .* "
                           r"takes `MEK\{pS218\}`"),
        ]],
    # a_chain_is_refused_where_round_seven_found_it_unfaithful
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # Steps undoing each other through a molecule made new.
            ([(("p: K phosphorylates A at S1", "c: A{pS1} becomes A"), "fold")],
             _rate_of("PopulationTransition", "k", "k", based_on="mass_action"),
             r"its rows undo each other"),
        ]],
    # a_chain_is_refused_where_round_eight_found_it_unfaithful
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # A removal as the last row: what it takes away is its claim.
            ([(("r1: A phosphorylates M at S1", "r2: M{pS1} decreases A"), "fold")],
             _rate_of("DecreaseAmount", "k/obj_1^2", "k"),
             r"by row 'r1', A raises the reaction of row 'r2', but the rate of rule 'r1_r2_r0' falls "
             r"as A rises, beside what mass action does"),
            ([(("r1: K phosphorylates M at S1", "r2: M{pS1} decreases A"), "joint")],
             _scheme("DecreaseAmount", "enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ ka"
                     "\nsubj_1() + obj_1() >> subj_1() @ kc/(1 + amount(enz_0()))", "ka", "kc",
                     policy="joint"),
             r"by row 'r1', K raises the reaction of row 'r2', but the chain's net rate falls"),
            # A subject the reaction takes bound in a complex, as Michaelis and Menten's step does.
            ([(("r1: A inhibits E", "r2: A -> B by E"), "joint")],
             _scheme("Conversion",
                     "subj_1(s=None) + obj_from_0_1(e=None) | subj_1(s=1) % obj_from_0_1(e=1) "
                     "@ kon, koff\nsubj_1(s=1) % obj_from_0_1(e=1) >> subj_1(s=None) + obj_to_0_1() "
                     "@ kc*amount(A())", "kon", "koff", "kc", policy="joint"),
             r"by row 'r1', A lowers the reaction of row 'r2', but the rate of rule 'r1_r2_r1' rises "
             r"as A rises"),
            # A step's activity written over the one the last row turns.
            ([(("r1: K phosphorylates R{kinase:off} at Y3", "r2: D activates R{pY3}"), "fold")],
             _rate_of("Activation", "k*subj_1", "k"),
             r"row 'r1' writes R's 'kinase' activity and the chain's last steps its 'activity'"),
            # A form folded away, seeded where nothing forms its molecule from what the model starts with.
            ([(("q1: A becomes C", "q2: C moves from cytoplasm to nucleus"), "fold"),
              ("l1: C becomes A", "mass_action")], _rate_of("Translocation", "k", "k"),
             r"folds `C\{@cytoplasm\}` away .* but seed 'C' \(nothing forms it from what the model "
             r"starts with\) starts it"),
            # A removal made by another row's conversion is no step of its own.
            ([(("r1: A is degraded", "r2: A -> L by T"), "joint")], _joint_scheme(
                "Conversion", "subj_1() + obj_from_0_1() >> subj_1() + obj_to_0_1() @ k1", "k1"),
             r"no rule of the scheme makes row 'r1''s claim"),
            # The last row's own catalyst carries no row folded before it.
            ([(("x: E inhibits A", "r: E phosphorylates A at T1"), "joint")], _joint_scheme(
                "Phosphorylation", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ "
                "k*amount(subj_0)", "k"),
             r"its subject E is the catalyst of a step the scheme writes"),
        ]],
    # a_chain_is_refused_where_round_nine_found_it_unfaithful
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # A step driving its row only through a partner it leaves bound, which no rule takes.
            ([("b: IKBA binds NFKB", "indra_default"), (("r1: IKK phosphorylates IKBA{!NFKB} at S32",
                                                          "r2: NFKB phosphorylates X at S1"), "joint")],
             _joint_scheme("Phosphorylation", "enz_0() + sub_0(mod_0='off') >> enz_0() + "
                           "sub_0(mod_0='on') @ k0\nenz_1() + sub_1(mod_1='off') >> enz_1() + "
                           "sub_1(mod_1='on') @ kc", "k0", "kc"),
             r"row 'r1''s step makes `IKBA\{pS32\}`, which no row it drives names"),
        ]],
    # a_folded_row_with_no_effect_of_its_own_is_refused
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # A conversion making A is no synthesis of A: the synthesis row would leave no trace.
            ([(("r1: X -> A", "r2: A is produced", "r3: T phosphorylates A at T2"), "joint")],
             _joint_scheme("Phosphorylation", "obj_from_0_0() >> obj_to_0_0() @ k0\n"
                           "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ k2", "k0", "k2"),
             r"no rule of the scheme makes row 'r2''s claim"),
            # A row on the last row's own catalyst, read as that catalyst, carries nothing.
            ([(("r1: E activates E", "r2: E phosphorylates A at T1"), "fold")],
             _rate_of("Phosphorylation", "k*subj_0", "k"),
             r"Its subject E is the last row's own catalyst"),
        ]],
    # a_chain_is_refused_where_round_ten_found_it_unfaithful
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # A rule reading the step's own kinase round the step.
            ([(_RAF_MEK_ERK, "joint")], _joint_scheme(
                "Phosphorylation", _STEP_BACK_0 + "enz_1() + sub_1(mod_1='off') >> enz_1() + "
                "sub_1(mod_1='on') @ kc\nenz_0() + sub_1(mod_1='off') >> enz_0() + sub_1(mod_1='on') "
                "@ kx", "ka", "kd", "kc", "kx"), r"reading RAF round the step"),
        ]],
    # a_chain_is_refused_where_round_thirteen_found_it_unfaithful
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # RAF slowing its own step, a basal ERK rule beside it: the basal rule is row r2's.
            ([(_RAF_MEK_ERK, "joint")], _joint_scheme(
                "Phosphorylation", "enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ "
                f"ka/(amount(enz_0)*(1 + amount(enz_0)/K))\n{_STEP_1}\nsub_1(mod_1='off') >> "
                "sub_1(mod_1='on') @ kb", "ka", "K", "kc", "kb"),
             r"the net rate of row 'r1' falls as RAF rises"),
            # K inhibiting itself before its own written step: no claim left to sign.
            ([(("x: K inhibits K", "r1: K phosphorylates M at S1", "r2: M{pS1} phosphorylates E at T1"),
               "joint")], _joint_scheme(
                "Phosphorylation", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ "
                "ka/(1 + amount(subj_0)/Ki)\nsub_1(mod_1='on') >> sub_1(mod_1='off') @ kd\nenz_2() + "
                "sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc", "ka", "Ki", "kd", "kc"),
             r"its subject K is the catalyst of a step the scheme writes"),
            # D read falling in the rule that makes the activation it claims to raise.
            ([(("x: D activates X", "a: A activates X"), "joint")], _joint_scheme(
                "Activation", "subj_1() + obj_1(activity='inactive') >> subj_1() + "
                "obj_1(activity='active') @ ka/(1+amount(subj_0))", "ka"),
             r"D raises the reaction of row 'a', but the chain's net rate falls as D rises"),
        ]],
    # round fourteen: IkB's binding step read speeding NF-kB's import, against its sign.
    ([(("b: IKBA binds NFKB", "m: NFKB{~IKBA} moves from cytoplasm to nucleus"), "joint")],
     [_joint_scheme("Translocation", "members_0_0(members_1_0=None) + members_1_0(members_0_0=None)"
                    " | members_0_0(members_1_0=1) % members_1_0(members_0_0=1) @ kf, kr\n"
                    "agent_1(loc='cytoplasm') >> agent_1(loc='nucleus') @ ki*amount(members_0_0)**2",
                    "kf", "kr", "ki")], MechanismError,
     r"IKBA lowers the reaction of row 'm', but the chain's net rate rises as IKBA rises"),
    # round fifteen: the last row's rule written without its subject (FOS): no reaction to drive.
    ([(("b: TF increases FOS", "c: FOS phosphorylates S at S1"), "joint")],
     [_joint_scheme("Phosphorylation", "subj_0() >> subj_0() + obj_0() @ ks\nobj_0() >> None @ kd\n"
                    "sub_1(mod_1='off') >> sub_1(mod_1='on') @ k1", "ks", "kd", "k1")], MechanismError,
     r"no rule making row 'c''s claim \(b_c_r2\) takes `FOS`"),
    # round sixteen: FOS only on the way back; TF "raised" the phosphorylation it lowers.
    ([(("b: TF increases FOS", "c: FOS phosphorylates S at S1"), "joint")],
     [_joint_scheme("Phosphorylation", "subj_0() >> subj_0() + obj_0() @ ks\nobj_0() >> None @ kd\n"
                    "sub_1(mod_1='off') >> sub_1(mod_1='on') @ kq\nenz_1() + sub_1(mod_1='on') >> "
                    "enz_1() + sub_1(mod_1='off') @ kp", "ks", "kd", "kq", "kp")], MechanismError,
     r"no rule making row 'c''s claim \(b_c_r2\) takes `FOS`"),
    # round twenty-three: a folded tier's input read only past the row it drives (RAF on RSK, ERK
    # phosphorylated constitutively) bypasses that row.
    ([(("a: RAF phosphorylates MEK at S218", "b: MEK{pS218} phosphorylates ERK at T185",
        "c: ERK{pT185} phosphorylates RSK at S380"), "joint")], [_joint_scheme(
        "Phosphorylation", "sub_1(mod_1='off') >> sub_1(mod_1='on') @ kb\nsub_1(mod_1='on') >> sub_1("
        "mod_1='off') @ kd\nenz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc*amount("
        "enz_0)\nsub_2(mod_2='on') >> sub_2(mod_2='off') @ ke", "kb", "kd", "kc", "ke")],
     MechanismError, r"the scheme reads RAF nowhere"),
    # round twenty-three: the complex a binding makes, fed back to its own formation.
    ([(("x: E{!S} inhibits E", "b: E binds S"), "fold")],
     [_rate_of("Complex", "kf*(1+subj_0)", "kf", based_on="assembly")], MechanismError,
     r"E\{!S\}, which row 'b' makes, drives its reaction"),
    # round twenty-three: a folded row on a step's catalyst another folded row turns is still the
    # step's catalyst: refused, not dropped.
    ([(("h: L activates K", "a: K phosphorylates D at S1", "m: D{pS1} activates E",
        "j: K inhibits E", "p: E phosphorylates S at S1"), "joint")], [_joint_scheme(
        "Phosphorylation", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ ka*amount("
        "subj_0)\nsub_1(mod_1='on') >> sub_1(mod_1='off') @ kd\nenz_4() + sub_4(mod_4='off') >> "
        "enz_4() + sub_4(mod_4='on') @ kc*amount(subj_2)*amount(subj_3)\nsub_4(mod_4='on') >> sub_4("
        "mod_4='off') @ ke", "ka", "kd", "kc", "ke")], MechanismError,
     r"its subject K is the catalyst of a step the scheme writes"),
    # round twenty-two: a row driving a phosphatase that undoes the last row is reached through
    # it: OKA read raising the phosphatase it inhibits is refused.
    ([_OKA_PP2A], [_joint_scheme(
        "Phosphorylation", _OKA_STEP + "enz_1(activity='active') + sub_1(mod_1='on') >> enz_1("
        "activity='active') + sub_1(mod_1='off') @ kp*(1+100*amount(subj_0))\nenz_2() + sub_2(mod_2="
        "'off') >> enz_2() + sub_2(mod_2='on') @ kc", "kx", "kxb", "kp", "kc")], MechanismError,
     r"by row 'x', OKA raises the reaction of row 'p', but the net rate of row 'y'"),
    # round twenty-two: a folded row on a form of a step's own catalyst (K{pS5} beside K's step)
    # cannot be told from that step: refused, not dropped.
    ([(("a: K phosphorylates D at S1", "m: D{pS1} activates E", "x: K{pS5} inhibits E",
        "p: E phosphorylates S at S1"), "joint"), ("l: L phosphorylates K at S5", "indra_default")],
     [_joint_scheme("Phosphorylation", _STEP_BACK_0 + "enz_3() + sub_3(mod_3='off') >> enz_3() + "
                    "sub_3(mod_3='on') @ kc*amount(subj_1)*(1+100*amount(subj_2))\nsub_3(mod_3='on')"
                    " >> sub_3(mod_3='off') @ ke", "ka", "kd", "kc", "ke")], MechanismError,
     r"its subject K is the catalyst of a step the scheme writes"),
    # round twenty-one: a step feeding a folded row's object carries no subject of it: L read
    # nowhere.
    ([(("m: K phosphorylates E at S1", "x: L activates E{pS1}", "p: E{activity:on} phosphorylates "
        "S at S1"), "joint")], [_joint_scheme(
        "Phosphorylation", _STEP_BACK_0 + "E(S1='p') + sub_2(mod_2='off') >> E(S1='p') + sub_2("
        "mod_2='on') @ kc\nsub_2(mod_2='on') >> sub_2(mod_2='off') @ ke", "ka", "kd", "kc", "ke")],
     MechanismError, r"the scheme reads L nowhere"),
    # round twenty: a folded MEK read only on RSK's way back is no trace of RAF's step.
    ([(("r1: RAF phosphorylates MEK at S218", "r2: MEK{pS218} phosphorylates ERK at T185",
        "r3: ERK phosphorylates RSK at S380"), "joint")], [_joint_scheme(
        "Phosphorylation", _STEP_BACK_0 + "sub_2(mod_2='off') >> sub_2(mod_2='on') @ kc\nsub_2("
        "mod_2='on') >> sub_2(mod_2='off') @ ke*amount(enz_1)", "ka", "kd", "kc", "ke")],
     MechanismError, r"no rule making row 'r2''s claim \(r1_r2_r3_r2\) takes `MEK\{pS218\}`"),
    # round twenty: a step's product is no input, yet still the reaction's product fed back.
    ([(("r1: K phosphorylates B at S1", "x: B{pS1} inhibits E", "p: A -> B by E"), "joint")],
     [_joint_scheme("Conversion", _STEP_BACK_0 + "subj_2()+obj_from_0_2() >> subj_2()+obj_to_0_2() "
                    "@ kc*(1+amount(B(S1='p')))", "ka", "kd", "kc")], MechanismError,
     r"B\{pS1\}, which row 'p' makes, drives its reaction through the chain"),
    # round twenty: a binding driving a folded row no way carries it nowhere.
    ([(("r1: EGF binds EGFR", "r2: EGFR phosphorylates SHC at Y317",
        "r3: SHC{pY317} phosphorylates GRB2 at Y1"), "joint")], [_joint_scheme(
        "Phosphorylation", _EGF_BINDS + "enz_2()+sub_2(mod_2='off') >> enz_2()+sub_2(mod_2='on') @ "
        "kc", "kf", "kr", "kc")], MechanismError, r"the scheme reads EGFR nowhere"),
    # round nineteen: K's step feeds a folded control row whose D the rate reads in every form.
    ([(("r1: K phosphorylates D at S1", "x: D inhibits E", "p: E phosphorylates S at S1"),
       "joint")], [_joint_scheme(
        "Phosphorylation", _STEP_BACK_0 + "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2="
        "'on') @ kc/(1+amount(subj_1)/Ki)\nsub_2(mod_2='on') >> sub_2(mod_2='off') @ ke", "ka",
        "kd", "kc", "Ki", "ke")], MechanismError, r"no rule making row 'x''s claim \(r1_x_p_r2\) "
     r"takes `D\{pS1\}`"),
    # round nineteen: RAF phosphorylating S round a folded MEK -> ERK: the rows MEK drives count.
    ([(("a: RAF phosphorylates MEK at S218", "b: MEK{pS218} phosphorylates ERK at T185",
        "p: ERK{pT185} phosphorylates S at S1"), "joint")], [_joint_scheme(
        "Phosphorylation", "enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ ka\n"
        "sub_0(mod_0='on') >> sub_0(mod_0='off') @ kd\nsub_2(mod_2='off') >> sub_2(mod_2='on') @ "
        "kc*amount(enz_1)\nsub_2(mod_2='on') >> sub_2(mod_2='off') @ ke\nenz_0() + sub_2(mod_2="
        "'off') >> enz_0() + sub_2(mod_2='on') @ kby", "ka", "kd", "kc", "ke", "kby")],
     MechanismError, r"reading RAF round the step"),
    # round eighteen: an activation of RAS is no input of a GEF's GTP, another site: its step
    # must feed the GEF's rule.
    ([(("x: X activates RAS", "g: SOS is a GEF for RAS"), "joint")], [_joint_scheme(
        "Gef", "subj_0()+obj_0(activity='inactive') >> subj_0()+obj_0(activity='active') @ kx\n"
        "obj_0(activity='active') >> obj_0(activity='inactive') @ kd\ngef_1()+ras_1(activity="
        "'inactive',gtpbound='inactive') >> gef_1()+ras_1(activity='inactive',gtpbound='active') @ "
        "kg\nras_1(gtpbound='active') >> ras_1(gtpbound='inactive') @ kh", "kx", "kd", "kg", "kh")],
     MechanismError, r"no rule making row 'g''s claim \(x_g_r2\) takes `RAS\{activity:on\}`"),
    # round eighteen: a folded input read only in a product-first line's undo half reads nowhere.
    ([(("x: S inhibits K", "p: K phosphorylates S at S1"), "joint")], [_joint_scheme(
        "Phosphorylation", "enz_1() + sub_1(mod_1='on') | enz_1() + sub_1(mod_1='off') @ "
        "kq/(1+amount(subj_0)), kc", "kq", "kc")], MechanismError, r"the scheme reads S nowhere"),
    # round seventeen: no rule makes the claim at all: said so, not asked to take PX.
    ([(("b: TF increases PX", "c: PX autophosphorylates at S1"), "joint")],
     [_joint_scheme("Autophosphorylation", "subj_0() >> subj_0() + obj_0() @ ks\nobj_0() >> None @ "
                    "kd", "ks", "kd")], MechanismError, r"no rule makes row 'c''s claim: write it"),
])
def test_a_chain_is_refused_where_a_fuzz_round_found_it_unfaithful(rows, definitions, error, match):
    with pytest.raises(error, match=match):
        _build(rows, *definitions)


@pytest.mark.parametrize("rows, definitions, expect", [
    # a_chain_builds_and_signs_where_round_three_found_it_refused
    *[(rows, [definition], {"implied": implied, "derived": derived}) for rows,definition,implied,derived in [
            # MEK read: its pS218 is what the rate follows.
            ([(("x: Drug inhibits MEK", "p: MEK{pS218} phosphorylates ERK at T185"), "fold"),
              ("r: RAF phosphorylates MEK at S218", "indra_default")],
             _rate_of("Phosphorylation", "k*enz_1/(1+subj)", "k"),
             {"inhibited_by": ["Drug"], "activated_by": ["MEK"]}, {}),
            # A trace carried along the steps on the catalyst's way, through a binding or a move.
            ([(("r0: SOS activates RAS", "r1: RAS{activity:on} binds RAF",
                "r2: RAF{!RAS} phosphorylates MEK at S218"), "fold")],
             _rate_of("Phosphorylation", "k*subj_0", "k"), {"activated_by": ["SOS"]}, {}),
            ([(("r0: SOS activates RAS", "r1: RAS{activity:on} binds RAF",
                "r2: RAF{!RAS} phosphorylates MEK at S218"), "fold")],
             _rate_of("Phosphorylation", "k*subj_0*members_1_1", "k"),
             {"activated_by": ["SOS", "RAF"]}, {}),
            ([(("r0: K phosphorylates ERK at T185", "r1: ERK{pT185} moves from cytoplasm to nucleus",
                "r2: ERK{pT185, @nucleus} phosphorylates S at S1"), "fold")],
             _rate_of("Phosphorylation", "k*enz_0", "k"), {"activated_by": ["K"]}, {}),
            ([(("r0: A -> B by U", "r1: B -> E", "r2: S -> P by E"), "fold")],
             _rate_of("Conversion", "k*subj_0", "k"), {"activated_by": ["U"]}, {}),
            # A folded binding's ligand, read, is its input, signed along the chain.
            ([(("c: E binds L", "p: E{!L} phosphorylates S at S1"), "fold")],
             _rate_of("Phosphorylation", "k*members_1_0", "k"), {"activated_by": ["L"]}, {}),
            ([(("c: E binds L", "p: E{!L} phosphorylates S at S1"), "fold")],
             _rate_of("Phosphorylation", "k/(1+members_1_0/K)", "k", "K"), {"activated_by": ["L"]},
             {"activated_by_0": "inhibited_by"}),
            # Ligand-induced autophosphorylation: the bond the folded binding makes is left off.
            ([(("r1: EGF binds EGFR", "r2: EGFR{!EGF} autophosphorylates at Y1068"), "fold")],
             _rate_of("Autophosphorylation", "k*members_0_0", "k"), {"activated_by": ["EGF"]}, {}),
            # A conversion using up the next row's catalyst lowers it.
            ([(("r1: E -> F by K", "r2: E phosphorylates A at S1"), "fold")], _PHOS,
             {"inhibited_by": ["K"]}, {"inhibited_by_0": "activated_by"}),
        ]],
    # a_joint_scheme_builds_where_round_three_found_it_refused
    *[(*_joint(rows, scheme, parameters), {}) for rows,scheme,parameters in [
            # C sequestering E inactive, the reaction on E free.
            (_ON_OFF, "subj_0(obj_0=None) + obj_0(subj_0=None, activity='active') | "
                      "subj_0(obj_0=1) % obj_0(subj_0=1, activity='inactive') @ kon, koff\n"
                      f"{_STEP_Y}\n{_REAC_R}", ("kon", "koff", "ka", "kc")),
            # C read, D left out of the rules.
            (("r1: C increases D", "r2: D decreases A"), "obj_1() >> None @ k1*amount(subj_0)",
             ("k1",)),
            # A binding read by its ligand, as a rate reads it.
            (("c: EGF binds EGFR", "p: EGFR{!EGF} phosphorylates S at Y1"),
             "sub_1(mod_1='off') >> sub_1(mod_1='on') @ kc*amount(members_0_0)", ("kc",)),
            # Two inputs of one name read by one amount: each amount is one input's.
            (("x: C{pS1} activates A", "x1: C activates A", "y: K phosphorylates C at S1",
              "conv: A becomes B"),
             "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kp\n"
             "source_3() >> target_3() @ k*amount(C)", ("kp", "k")),
        ]],
    # a_chain_builds_and_signs_where_round_four_found_it_wrong
    *[(rows, [definition], {"implied": implied, "derived": derived}) for rows,definition,implied,derived in [
            # A phosphatase undoing what the kinase makes acts beside it: no second way, opposite.
            ([(("r: RAF phosphorylates MEK at S218", "d: PP2A dephosphorylates MEK at S218",
                "p: MEK{pS218} phosphorylates ERK at T185"), "fold")],
             _rate_of("Phosphorylation", "k*enz_0/(1 + enz_1)", "k"),
             {"activated_by": ["RAF"], "inhibited_by": ["PP2A"]}, {}),
            # A control row feeds no phosphatase it does not turn: C stays an inhibitor, reversed.
            ([(("x: C inhibits E", "d: P dephosphorylates E at S5", "p: E{pS5} phosphorylates S at S1"),
               "fold")], _rate_of("Phosphorylation", "k*subj_0/(1 + enz_1/K)", "k", "K"),
             {"inhibited_by": ["C", "P"]}, {"inhibited_by_0": "activated_by"}),
            # A step feeding a control row that ends the chain composes into its activation.
            ([(("p: CDK7 phosphorylates CDK1 at T161", "a: CycB activates CDK1{pT161}"), "fold")],
             _rate_of("Activation", "k*enz_0", "k"), {"activated_by": ["CDK7"]}, {}),
            # A binding of the last row's own enzyme, the receptor named first.
            ([(("r1: EGFR binds EGF", "r2: EGFR{!EGF} autophosphorylates at Y1068"), "fold")],
             _rate_of("Autophosphorylation", "k*members_1_0", "k"), {"activated_by": ["EGF"]}, {}),
        ]],
    # a_chain_builds_and_signs_where_round_five_found_it_wrong
    *[(rows, [definition], {"implied": implied, "derived": derived}) for rows,definition,implied,derived in [
            # An inhibitor or GAP drives a binding, as an activator or GEF does.
            ([(("r0: NF1 is a GAP for RAS", "r1: RAS{gtpbound:on} binds RAF",
                "r2: RAF{!RAS} phosphorylates MEK at S218"), "fold")],
             _rate_of("Phosphorylation", "k/(1+gap_0/K)", "k", "K"), {"inhibited_by": ["NF1"]}, {}),
            # The trace carried through a move and a binding of what moved.
            ([(("r0: K phosphorylates A at S1", "r1: A{pS1} moves from cytoplasm to nucleus",
                "r2: A{pS1, @nucleus} binds B", "r3: B{!A} phosphorylates S at T1"), "fold")],
             _rate_of("Phosphorylation", "k*enz_0", "k"), {"activated_by": ["K"]}, {}),
            # A phosphatase before its kinase lowers the catalyst, as after it.
            ([(("k: P dephosphorylates M at S1", "j: K phosphorylates M at S1",
                "r: M{pS1} phosphorylates A at S2"), "fold")],
             _rate_of("Phosphorylation", "kc*enz_1*enz_0", "kc"),
             {"inhibited_by": ["P"], "activated_by": ["K"]}, {"inhibited_by_0": "activated_by"}),
            # What a row with no subject converts on is its input, signed along the chain.
            ([(("j: X becomes K", "k: R phosphorylates K at S1", "r: K{pS1} phosphorylates A at S2"),
               "fold")], _rate_of("Phosphorylation", "kc*enz_1/(1+source_0)", "kc"),
             {"activated_by": ["X", "R"]}, {"activated_by_0": "inhibited_by"}),
            # An intermediate written in a state is composed away, not a catalyst folded out.
            ([(("r1: A becomes B{pS1}", "r2: B{pS1} becomes C"), "fold")],
             _rate_of("PopulationTransition", "k", "k", based_on="mass_action"), {}, {}),
            # A control row before a composed step drives the composite.
            ([(("x: D0 inhibits A", "y: A becomes B", "z: B becomes C"), "fold")],
             _rate_of("PopulationTransition", "k/(1+subj_0)", "k", based_on="mass_action"),
             {"inhibited_by": ["D0"]}, {}),
        ]],
    # a_joint_scheme_builds_where_round_five_found_it_refused
    *[(*_joint(rows, scheme, parameters), {}) for rows,scheme,parameters in [
            # Every step of a GEF -> RAS -> RAF cascade written, each control step checked against the
            # row it drives.
            (("g: SOS is a GEF for RAS", "x: RAS{gtpbound:on} activates RAF",
              "r: RAF{activity:on} phosphorylates MEK at S218"),
             "gef_0() + ras_0(gtpbound='inactive') >> gef_0() + ras_0(gtpbound='active') @ kg\n"
             "subj_1(gtpbound='active') + obj_1(activity='inactive') >> "
             "subj_1(gtpbound='active') + obj_1(activity='active') @ ka\n"
             "enz_2(activity='active') + sub_2(mod_2='off') >> enz_2(activity='active') + "
             "sub_2(mod_2='on') @ kc", ("kg", "ka", "kc")),
            # A Michaelis-Menten step rate reads the subject twice: one amount.
            (("x: D activates E", "y: Q inhibits E", "p: E{activity:on} phosphorylates S at S1"),
             "obj_0(activity='inactive') >> obj_0(activity='active') @ "
             "k0*amount(subj_0)/(K + amount(subj_0))\n"
             "subj_1() + obj_1(activity='active') >> subj_1() + obj_1(activity='inactive') @ ki\n"
             "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc", ("k0", "K", "ki", "kc")),
        ]],
    # a_chain_builds_where_round_six_found_it_refused
    *[(rows, [definition], {"implied": implied}) for rows,definition,implied in [
            # Two kinases of one site act side by side, each an input.
            ([(("a: RAF phosphorylates MEK at S218", "b: BRAF phosphorylates MEK at S218",
                "p: MEK{pS218} phosphorylates ERK at T185"), "fold")],
             _rate_of("Phosphorylation", "k*enz_0+k2*enz_1", "k", "k2"),
             {"activated_by": ["RAF", "BRAF"]}),
            # A control subject the reaction takes in a sub-form: signed by its coefficient.
            ([(("x: S{pS1} inhibits K", "r: K phosphorylates S at S2"), "fold"),
              ("l: Q phosphorylates S at S1", "indra_default")],
             _rate_of("Phosphorylation", "k/(1+subj_0)", "k"), {}),
            # A composed self-modification drives nothing of its own.
            ([(("a: E{@cytoplasm} autophosphorylates at Y10", "b: E{pY10} is degraded"), "fold")],
             _rate_of("DecreaseAmount", "k", "k"), {}),
            # What a row with no subject converts on, read, carries it.
            ([(("r0: X becomes K", "r1: K increases T"), "fold")],
             _rate_of("IncreaseAmount", "k*source_0", "k"), {"activated_by": ["X"]}),
            # A molecule written free of a partner is no complex.
            ([(("a: K phosphorylates S at S1", "b: S{pS1, ~X} is degraded"), "fold"),
              ("l: X binds S", "indra_default")], _rate_of("DecreaseAmount", "k", "k"),
             {"activated_by": ["K"]}),
            # A substrate activating its kinase, then phosphorylated and degraded.
            ([(("x: ERK activates RSK", "y: RSK phosphorylates ERK at S1", "z: ERK{pS1} is degraded"),
               "fold")], _rate_of("DecreaseAmount", "k*subj_0", "k"), {}),
        ]],
    # a_chain_builds_where_round_seven_refused_it
    *[([rows, *_FOXO] if "FOXO" in str(rows) else [rows], [definition], {"implied": kinds}) for rows,definition,kinds in [
            # Each written step feeds the nearest row it drives, which feeds the next.
            ((("x: K phosphorylates S at S1", "u: E3 ubiquitinates S{pS1} at K48",
               "d: S{ubK48} is degraded"), "joint"),
             _scheme("DecreaseAmount",
                     "enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ k0\n"
                     "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ k1\n"
                     "obj_2() >> None @ kd", "k0", "k1", "kd", policy="joint"), {}),
            # A removal feeds the next row the form it leaves.
            ((("a: PP2A dephosphorylates FOXO at T24", "m: FOXO moves from cytoplasm to nucleus"),
              "joint"),
             _scheme("Translocation",
                     "enz_0() + sub_0(mod_0='on') >> enz_0() + sub_0(mod_0='off') @ k0\n"
                     "agent_1(mod_0='off', loc='cytoplasm') >> agent_1(mod_0='off', loc='nucleus') @ k1",
                     "k0", "k1", policy="joint"), {}),
            # What a move moves carries it to the row acting where it went.
            ((("m: TF moves from cytoplasm to nucleus", "t: TF{@nucleus} increases G"), "fold"),
             _rate_of("IncreaseAmount", "k*agent_0", "k"), {"activated_by": ["TF"]}),
        ]],
    # a_chain_builds_where_round_eight_refused_it
    *[(rows, [definition], {} if kinds is None else {"implied": kinds}) for rows,definition,kinds in [
            # A row's bond held where the scheme writes its molecule in a complex with another.
            ([("r1: EGF binds EGFR", "indra_default"), ("r2: GRB2 binds EGFR{!EGF}", "written")],
             _scheme("Complex", "members_0(members_1=None) + members_1(members_0=None) | "
                     "members_0(members_1=1) % members_1(members_0=1) @ kf, kr", "kf", "kr"), None),
            # A basal rule beside the catalysis the step feeds.
            ([(_RAF_MEK_ERK, "joint")], _joint_scheme(
                "Phosphorylation", _STEP_0 + "\nenz_1() + sub_1(mod_1='off') >> enz_1() + "
                "sub_1(mod_1='on') @ kc\nsub_1(mod_1='off') >> sub_1(mod_1='on') @ kb", "ka", "kc", "kb"),
             {}),
            # A phosphotransfer is the next row's reaction, not the way back of the donor's step.
            ([(("x: D inhibits HK", "r1: HK autophosphorylates at H1",
                "r2: HK{pH1} phosphorylates RR at D1"), "joint")], _joint_scheme(
                "Phosphorylation", "enz_1(H1='u') >> enz_1(H1='p') @ k1\nHK(H1='p') + sub_2(mod_2='off') "
                ">> HK(H1='u') + sub_2(mod_2='on') @ kt/(1 + amount(subj_0)/Ki)", "k1", "kt", "Ki"),
             {"inhibited_by": ["D"]}),
        ]],
    # a_chain_builds_where_round_ten_refused_it
    *[(rows, [definition], {}) for rows,definition in [
            # Two rows making one claim with two forms of one kinase: each rule its own row's.
            ([(("m: K moves from cytoplasm to nucleus", "r1: K{@cytoplasm} phosphorylates S at S1",
                "r2: K{@nucleus} phosphorylates S at S1"), "joint")], _joint_scheme(
                "Phosphorylation", "agent_0(loc='cytoplasm') >> agent_0(loc='nucleus') @ km\n"
                "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ k1\n"
                "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ k2", "km", "k1", "k2")),
            # An inactivation is no removal of the active form.
            ([(("x: CSK inhibits SRC", "r: SRC{activity:on} is degraded"), "joint"),
              ("l: V activates SRC", "indra_default")], _joint_scheme(
                "DecreaseAmount", "subj_0() + obj_0(activity='active') >> subj_0() + "
                "obj_0(activity='inactive') @ ki\nobj_1() >> None @ kd", "ki", "kd")),
            # The last row's own enzyme is no driver's sign by its mass action.
            ([(("r1: CAMK2 autophosphorylates at T305", "r2: CAMK2{-pT305} phosphorylates S at S1"),
               "joint")], _joint_scheme(
                "Phosphorylation", "enz_0(T305='u') >> enz_0(T305='p') @ ka\nenz_1() + "
                "sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kc", "ka", "kc")),
            # A binding step feeding the row that writes its bond.
            ([(_EGF_EGFR_ROWS, "joint")], _joint_scheme(
                "Phosphorylation", _EGF_BINDS + "enz_1() + sub_1(mod_1='off') >> enz_1() + "
                "sub_1(mod_1='on') @ kc", "kf", "kr", "kc")),
        ]],
    # a_chain_is_signed_by_its_total_effect
    *[(rows, [definition], {"ways": ways, "derived": derived}) for rows,definition,ways,derived in [
            # Each written step's subject signed by its total effect on the chain's net rate, its
            # step's product solved: C speeding its own step's way back still lowers E's activity.
            ([(_ON_OFF, "joint")], _joint_scheme(
                "Phosphorylation", "subj_0() + obj_0(activity='active') | subj_0() + "
                f"obj_0(activity='inactive') @ ki, kr\n{_STEP_Y}\n{_REAC_R}", "ki", "kr", "ka", "kc"),
             {"C": -1, "K": 1}, {}),
            # E speeding its step's way back too still raises C's making.
            ([(("r1: A -> B by E", "r2: B -> C by F"), "joint")], _joint_scheme(
                "Conversion", "subj_0() + obj_from_0_0() | subj_0() + obj_to_0_0() @ kf, kr\n"
                "subj_1() + obj_from_0_1() >> subj_1() + obj_to_0_1() @ kc", "kf", "kr", "kc"),
             {"E": 1}, {}),
            # P slowing a reaction that makes its own claim and the next: J falls with P, as P's row
            # says.
            ([(("r1: P dephosphorylates E at Y1", "r2: E{pY1} phosphorylates S at T1"), "joint")],
             _joint_scheme("Phosphorylation", "E(Y1='u') >> E(Y1='p') @ kp\nE(Y1='p') + "
                           "sub_1(mod_1='off') >> E(Y1='u') + sub_1(mod_1='on') @ kc/(1 + amount(P()))",
                           "kp", "kc"), {"P": -1}, {}),
            # J not moving with RAF, which speeds its step's way back as much as the step: signed by
            # its direct effect, on its own step's net rate.
            ([(("a: RAF phosphorylates MEK at S218", "p: MEK phosphorylates ERK at T185"), "joint")],
             _joint_scheme("Phosphorylation", f"{_STEP_0}\nsub_0(mod_0='on') >> sub_0(mod_0='off') @ "
                           "kd*amount(enz_0)\nenz_1(mod_0='on') + sub_1(mod_1='off') >> "
                           "enz_1(mod_0='on') + sub_1(mod_1='on') @ kc", "ka", "kd", "kc"),
             {"RAF": 1}, {}),
            # No chain J (no closed form, or nothing left at steady state): nothing claimed, warned.
            ([(_RAF_MEK_ERK, "joint")], _joint_scheme(
                "Phosphorylation", _MM_STEP_0 + "enz_0(sub_0=1) % sub_0(mod_0='off', enz_0=1) | "
                "enz_0(sub_0=1) % sub_0(mod_0='on', enz_0=1) @ kc0, kb*amount(enz_0)\n"
                "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kc",
                "kf", "kr", "ku", "kc0", "kb", "kc"), {"RAF": None}, {}),
            ([(_RAF_MEK_ERK, "joint")], _joint_scheme(
                "Phosphorylation", _STEP_0 + "\nenz_0() + sub_0(mod_0='on') >> enz_0() @ kx\n"
                "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kc", "ka", "kx", "kc"),
             {"RAF": None}, {}),
            ([(_RAF_MEK_ERK + ("r3: ERK{pT185} phosphorylates RSK at S380",), "joint")],
             _joint_scheme("Phosphorylation", _STEP_0 + "\nenz_1() + sub_1(mod_1='off') >> enz_1() + "
                           "sub_1(mod_1='on') @ kc\nenz_2() + sub_2(mod_2='off') >> enz_2() + "
                           "sub_2(mod_2='on') @ ke\nRAF() + MEK(S218='u') + ERK(T185='p') >> RAF() + "
                           "MEK(S218='p') + ERK(T185='u') @ kx", "ka", "kc", "ke", "kx"),
             {"RAF": None, "MEK": None}, {}),
            # A folded input read only by a step nothing undoes: without it the chain's steady state is
            # the seed's, no net rate shows its effect, and it is claimed nothing.
            ([(("x: D inhibits RAF", "r: RAF phosphorylates MEK at S218",
                "p: MEK{pS218} phosphorylates ERK at T202"), "joint")], _joint_scheme(
                "Phosphorylation",
                "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kr*amount(subj_0)\n"
                "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc", "kr", "kc"),
             {"RAF": None}, {"inhibited_by_0": "modulated_by"}),
            ([(_X_R1_R2, "joint")], _joint_scheme(
                "Phosphorylation", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ ka\n"
                "sub_1(mod_1='off') >> sub_1(mod_1='on') @ kb*amount(subj_0)\n"
                "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc", "ka", "kb", "kc"),
             {"K": 1}, {"inhibited_by_0": "activated_by"}),
        ]],
    # a_chain_builds_where_round_eleven_refused_or_crashed
    *[(rows, [definition], {"ways": ways, "derived": derived}) for rows,definition,ways,derived in [
            # A step nothing undoes fixes the chain's flux: D on E3 does not move it, and is signed by
            # its direct effect, on E3's own reaction.
            ([(("x: D inhibits E3", "r1: K phosphorylates S at S1", "r2: E3 decreases S{pS1}"),
               "joint")], _joint_scheme("DecreaseAmount", f"{_S1_STEP}\nsubj_2() + obj_2() >> "
                                        "subj_2() @ kd/(1 + amount(subj_0))", "ka", "kd"),
             {"K": 1}, {}),
            # E3 made by another row still drives its step.
            ([(("r1: K phosphorylates S at S1", "r2: E3 ubiquitinates S{pS1} at K48",
                "r3: S{pS1, ubK48} is degraded"), "joint"), ("s: TF increases E3", "indra_default")],
             _joint_scheme("DecreaseAmount", "enz_0() + sub_0(mod_0='off') >> enz_0() + "
                           "sub_0(mod_0='on') @ k0\nenz_1() + sub_1(mod_1='off') >> enz_1() + "
                           "sub_1(mod_1='on') @ k1\nobj_2() >> None @ kd", "k0", "k1", "kd"),
             {"K": 1, "E3": 1}, {}),
            # A chain J that can pass a pole shows no sign (warned of), and no longer crashes.
            ([(("r1: A -> M by E", "r2: M -> B by F"), "joint")], _joint_scheme(
                "Conversion", "subj_0() + obj_from_0_0() >> subj_0() + obj_to_0_0() @ ks*(1 - kx)\n"
                "subj_1() + obj_from_0_1() >> subj_1() + obj_to_0_1() @ kc", "ks", "kx", "kc"),
             {"E": None}, {}),
            # A step's subject the last row changes stays unsigned on J, and no longer crashes.
            ([(("a: K phosphorylates M at S218", "b: M{pS218} phosphorylates K at T5"), "joint")],
             _joint_scheme("Phosphorylation", "enz_0() + sub_0(mod_0='off') >> enz_0() + "
                           "sub_0(mod_0='on') @ ka\nsub_0(mod_0='on') >> sub_0(mod_0='off') @ kd\n"
                           "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kc",
                           "ka", "kd", "kc"), {"K": 1}, {}),
            # Three conversions: what each step hands on is the chain's own, solved.
            ([(("r1: A -> B by E", "r2: B -> C by F", "r3: C -> D by G"), "joint")], _joint_scheme(
                "Conversion", "subj_0() + obj_from_0_0() | subj_0() + obj_to_0_0() @ k0, kr0\n"
                "subj_1() + obj_from_0_1() | subj_1() + obj_to_0_1() @ k1, kr1\nsubj_2() + "
                "obj_from_0_2() >> subj_2() + obj_to_0_2() @ k2", "k0", "kr0", "k1", "kr1", "k2"),
             {"E": 1, "F": 1}, {}),
            # A homodimer as the last row takes both partners in the form the step makes; its
            # chain J is quadratic, so K is claimed nothing.
            ([(("r1: K phosphorylates R at Y1", "r2: R{pY1} binds R{pY1}"), "joint")], _joint_scheme(
                "Complex", "enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ ka\n"
                "sub_0(mod_0='on') >> sub_0(mod_0='off') @ kd\nmembers_0_1(members_1_1=None) + "
                "members_1_1(members_0_1=None) | members_0_1(members_1_1=1) % "
                "members_1_1(members_0_1=1) @ kf, kr", "ka", "kd", "kf", "kr"), {"K": None}, {}),
            # A total effect whose sign depends on the parameters is unshown, not nil: warned of.
            ([(_ON_OFF, "joint")], _joint_scheme(
                "Phosphorylation", "subj_0() + obj_0(activity='active') | subj_0() + "
                "obj_0(activity='inactive') @ ka0, kd0\nsubj_1() + obj_1(activity='inactive') | "
                f"subj_1() + obj_1(activity='active') @ ka1, kd1\n{_REAC_R}", "ka0", "kd0", "ka1",
                "kd1", "kc"), {"C": None, "K": None}, {}),
            # A Michaelis-Menten step written to slow with K: no chain J to show it on, so K is
            # claimed nothing, and warned of.
            ([(("r1: K phosphorylates A at S1", "r2: A{pS1} phosphorylates B at T1"), "joint")],
             _joint_scheme("Phosphorylation", _MM_STEP_0.replace(
                 "enz_0(sub_0=1) % sub_0(mod_0='on', enz_0=1)",
                 "enz_0(sub_0=1) % sub_0(mod_0='off', enz_0=1)").replace(
                 "@ ku", "@ kcat/(1 + amount(enz_0)/K)^3") + "sub_0(mod_0='on') >> sub_0(mod_0='off') "
                 "@ kd\nenz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kc",
                 "kf", "kr", "kcat", "K", "kd", "kc"),
             {"K": None}, {}),
        ]],
    # a_chain_builds_where_round_twelve_refused_it
    *[(rows, [definition], {"ways": ways, "derived": derived}) for rows,definition,ways,derived in [
            # LMB slowing STAT3's export, a step's way back: read on the chain's net rate.
            ([(("x: LMB activates STAT3", "j: JAK phosphorylates STAT3 at Y705",
                "m: STAT3{pY705} moves from cytoplasm to nucleus",
                "t: STAT3{pY705, @nucleus} increases SOCS3"), "joint")], _joint_scheme(
                "IncreaseAmount", f"{_S1_STEP.replace('ka', 'kj')}\nagent_2(loc='cytoplasm') >> "
                "agent_2(loc='nucleus') @ ki\nagent_2(loc='nucleus') >> agent_2(loc='cytoplasm') @ "
                "ke/(1 + amount(subj_0))\nsubj_3() >> subj_3() + obj_3() @ kt", "kj", "ki", "ke", "kt"),
             {"JAK": 1}, {}),
            # A phosphatase row beside the kinase's: a reaction is the row's whose subject drives it.
            ([(("a: RAF phosphorylates MEK at S218", "c: RAF phosphorylates MEK{pS218} at S222",
                "p: PP2A dephosphorylates MEK{pS218, pS222} at S222",
                "b: MEK{pS218, pS222} phosphorylates ERK at T185"), "joint")], _joint_scheme(
                "Phosphorylation", f"{_STEP_0}\nenz_1() + sub_1(mod_1='off') >> enz_1() + "
                "sub_1(mod_1='on') @ kc\nenz_2() + sub_2(mod_2='on') >> enz_2() + sub_2(mod_2='off') "
                "@ kp\nenz_3() + sub_3(mod_3='off') >> enz_3() + sub_3(mod_3='on') @ kb",
                "ka", "kc", "kp", "kb"), {"RAF": 1, "PP2A": -1}, {}),
            # A transphosphorylation written as a step: its claim is the partner bound to the enzyme.
            ([(("a: VK binds VK", "b: VK{!VK} transphosphorylates at T1",
                "c: VK{pT1} phosphorylates ZAP at T2"), "joint")], _joint_scheme(
                "Phosphorylation", "members_0_0(members_1_0=None) + members_1_0(members_0_0=None) | "
                "members_0_0(members_1_0=1) % members_1_0(members_0_0=1) @ kf, kr\nenz_1(vk=1, "
                "T1='u') % enz_1(vk=1) >> enz_1(vk=1, T1='p') % enz_1(vk=1) @ kt\nenz_2() + "
                "sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc", "kf", "kr", "kt", "kc"),
             {"VK": None}, {}),
        ]],
    # a_chain_is_read_whole_where_round_twelves_review_found_it_not
    *[(rows, [definition], {"derived": derived}) for rows,definition,derived in [
            # A chain whose written step has no subject is read whole, as one with a subject is: D
            # slows what B's degradation drains, and a D written to speed it is recorded reversed.
            ([(_SUBJECTLESS, "joint")], _joint_scheme(
                "DecreaseAmount", "source_1() >> target_1() @ k0/(1 + amount(subj_0))\nobj_2() >> None "
                "@ kd", "k0", "kd"), {}),
            ([(_SUBJECTLESS, "joint")], _joint_scheme(
                "DecreaseAmount", "source_1() >> target_1() @ k0*amount(subj_0)\nobj_2() >> None @ kd",
                "k0", "kd"), {"inhibited_by_0": "activated_by"}),
            # Each way of MEK's step only an input drives: with both absent MEK{pS218} has no unique
            # steady state, in two tiers as in three, so neither is signed.
            ([(("x: D activates RAF", "y: P inhibits MEK", "a: RAF phosphorylates MEK at S218",
                "b: MEK{pS218} phosphorylates ERK at T185"), "joint")], _joint_scheme(
                "Phosphorylation", "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ "
                "ka*amount(subj_0)\nsub_2(mod_2='on') >> sub_2(mod_2='off') @ kd*amount(subj_1)\n"
                "enz_3() + sub_3(mod_3='off') >> enz_3() + sub_3(mod_3='on') @ kc", "ka", "kd", "kc"),
             {"activated_by_0": "modulated_by", "inhibited_by_0": "modulated_by"}),
        ]],
    # a_chain_is_read_as_round_thirteen_found_it_should_be
    *[(rows, [definition], {"derived": derived, "ways": ways}) for rows,definition,derived,ways in [
            # D read rising in the claim's rule but sequestering E in another: with no net rate,
            # nothing is claimed, not the written rate's sign.
            ([(("x: D activates E", "r: E phosphorylates B at T1"), "joint")], _joint_scheme(
                "Phosphorylation", "enz_1(subj_0=None) + sub_1(mod_1='off') >> enz_1(subj_0=None) + "
                "sub_1(mod_1='on') @ kc*amount(subj_0)/(K + amount(subj_0))\nsubj_0(enz_1=None) + "
                "enz_1(subj_0=None) | subj_0(enz_1=1) % enz_1(subj_0=1) @ kf, kr", "kc", "K", "kf", "kr"),
             {"activated_by_0": "modulated_by"}, {}),
            # A branch degrading B on its way out of a removal chain: A's removal is not the chain's.
            ([(("y: D inhibits K", "r0: A becomes B", "r1: K phosphorylates B at S1",
                "r2: B{pS1} is degraded"), "joint")], _joint_scheme(
                "DecreaseAmount", "source_1() >> target_1() @ k0\nenz_2() + sub_2(mod_2='off') >> "
                "enz_2() + sub_2(mod_2='on') @ ka/(1 + amount(subj_0)/Ki)\nsub_2(mod_2='off') >> None @ "
                "kdeg/(1 + amount(subj_0)/Ks)\nobj_3() >> None @ kd", "k0", "ka", "Ki", "kdeg", "Ks",
                "kd"), {"inhibited_by_0": "modulated_by"}, {"K": None}),
            # K's way, shown at sampled points alone, is not shown: unsigned, warned.
            ([(("r1: K phosphorylates M at S1", "r2: M{pS1} phosphorylates B at T1"), "joint")],
             _joint_scheme("Phosphorylation", "enz_0() + sub_0(mod_0='off') >> enz_0() + "
                           "sub_0(mod_0='on') @ ka/(1 + (amount(enz_0)/10000)**2)\nsub_0(mod_0='on') >> "
                           f"sub_0(mod_0='off') @ kd\n{_STEP_1}", "ka", "kd", "kc"), {}, {"K": None}),
            # A turnover running the last row's claim with no subject: K's own row is its step.
            ([(("a: K activates TF", "b: TF{activity:on} increases G"), "joint")],
             _joint_scheme("IncreaseAmount", _TF_TURNOVER, "ka", "ks", "kd"), {}, {"K": 1}),
            # Cetuximab blocking EGF's activation of EGFR: an input of that activation.
            ([(("x: CETUXIMAB inhibits EGFR", "a: EGF activates EGFR"), "fold")],
             _rate_of("Activation", "k*subj_1/(1+subj_0/K)", "k", "K"), {}, {}),
            ([(("x: CETUXIMAB inhibits EGFR", "a: EGF activates EGFR"), "fold")],
             _rate_of("Activation", "k*subj_1*subj_0", "k"), {"inhibited_by_0": "activated_by"}, {}),
            # IkB holding NF-kB from its import: a binding using up the free partner, which J
            # holds at its amount, so IkB's step is warned unshown.
            ([(("b: IKBA binds NFKB", "m: NFKB{~IKBA} moves from cytoplasm to nucleus"), "joint")],
             _joint_scheme("Translocation", "members_0_0(members_1_0=None) + members_1_0(members_0_0="
                           "None) | members_0_0(members_1_0=1) % members_1_0(members_0_0=1) @ kf, kr\n"
                           "agent_1(loc='cytoplasm') >> agent_1(loc='nucleus') @ ki", "kf", "kr", "ki"),
             {}, {"IKBA": None}),
            # A synthesis, then a binding of what it makes: no undoing, either member first.
            ([(("r1: TF increases S", "r2: L binds S"), "joint")], _joint_scheme(
                "Complex", "subj_0() >> subj_0() + obj_0() @ ks\nmembers_0_1(members_1_1=None) + "
                "members_1_1(members_0_1=None) | members_0_1(members_1_1=1) % members_1_1(members_0_1=1)"
                " @ kf, kr", "ks", "kf", "kr"), {}, {"TF": 1}),
        ]],
    # round fourteen
    *[(rows, [definition], {"implied": implied, "derived": derived, "ways": ways})
      for rows, definition, implied, derived, ways in [
            # A control row on a state the last row turns the same way: up, as INDRA's own sign
            # on the activity says (X, like EGF, lowers EGFR's activity: it speeds the turn).
            ([(("x: X inhibits EGFR", "a: EGF inhibits EGFR"), "fold"), _EGFR_ON],
             _rate_of("Inhibition", "k*subj_1*(1+subj_0/K)", "k", "K"),
             {"activated_by": ["X"]}, {}, {}),
            ([(("x: X inhibits EGFR", "a: EGF inhibits EGFR"), "fold"), _EGFR_ON],
             _rate_of("Inhibition", "k*subj_1/(1+subj_0/K)", "k", "K"),
             {"activated_by": ["X"]}, {"activated_by_0": "inhibited_by"}, {}),
            # A GEF before a GAP opposes the GAP's turn: an inhibitor of it.
            ([(("x: SOS1 is a GEF for KRAS", "g: NF1 is a GAP for KRAS"), "fold"),
              ("z: SOS2 is a GEF for KRAS", "indra_default")], _rate_of("Gap", "k*gap_1*gef_0", "k"),
             {"inhibited_by": ["SOS1"]}, {"inhibited_by_0": "activated_by"}, {}),
            # Control steps written before a control last row are inputs of it, fed nothing.
            ([(("x: CETUXIMAB inhibits EGFR", "a: EGF activates EGFR"), "joint")], _joint_scheme(
                "Activation", "subj_0() + obj_0(activity='active') >> subj_0() + "
                f"obj_0(activity='inactive') @ kx\n{_EGF_ON}", "kx", "ka"),
             {}, {}, {"CETUXIMAB": 1}),
            ([(("p: NF1 is a GAP for RAS", "g: SOS is a GEF for RAS"), "joint")], _joint_scheme(
                "Gef", "gap_0() + ras_0(gtpbound='active') >> gap_0() + ras_0(gtpbound='inactive') @ "
                "kh\ngef_1() + ras_1(gtpbound='inactive') >> gef_1() + ras_1(gtpbound='active') @ ka",
                "kh", "ka"), {}, {}, {"NF1": 1}),
            ([(("g: SOS is a GEF for RAS", "p: NF1 is a GAP for RAS"), "joint")], _joint_scheme(
                "Gap", "gef_0() + ras_0(gtpbound='inactive') >> gef_0() + ras_0(gtpbound='active') @ "
                "ka\ngap_1() + ras_1(gtpbound='active') >> gap_1() + ras_1(gtpbound='inactive') @ kh",
                "ka", "kh"), {}, {}, {"SOS": 1}),
            # A cofactor read raising EGF's activation: its step EGF's own rule, signed up.
            ([(("y: Z activates EGFR", "a: EGF activates EGFR"), "joint")], _joint_scheme(
                "Activation", "subj_1() + obj_1(activity='inactive') >> subj_1() + "
                "obj_1(activity='active') @ ka*(1 + amount(subj_0)/Ka)\nobj_1(activity='active') >> "
                "obj_1(activity='inactive') @ kd", "ka", "Ka", "kd"), {}, {}, {"Z": 1}),
            # A degradation rule removing several forms is one reaction, not branches.
            ([(("p: K phosphorylates PX at S1", "u: E3 ubiquitinates PX{pS1} at K48",
                "d: PX{ubK48} is degraded"), "joint")], _joint_scheme(
                "DecreaseAmount", f"{_STEP_0}\nsub_0(mod_0='on') >> sub_0(mod_0='off') @ kpp\nenz_1() + "
                "sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ ku\nobj_2() >> None @ kd",
                "ka", "kpp", "ku", "kd"), {}, {}, {"K": 1, "E3": 1}),
            # A catalyst made and degraded beside a production chain is no branch of it.
            ([(("x: D inhibits RAF", *_RAF_MEK_ERK), "joint")], _joint_scheme(
                "Phosphorylation", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ "
                "ka/(1+amount(subj_0))\nsub_1(mod_1='on') >> sub_1(mod_1='off') @ kd\nNone >> "
                "sub_1(mod_1='off') @ ks\nsub_1() >> None @ kt\nenz_2() + sub_2(mod_2='off') >> "
                "enz_2() + sub_2(mod_2='on') @ kc", "ka", "kd", "ks", "kt", "kc"),
             {"inhibited_by": ["D"]}, {}, {"RAF": 1}),
            # A step driving the reaction both ways is warned, not signed.
            ([(("a: K phosphorylates M at S1", "b: M{pS1} inhibits E",
                "p: E phosphorylates M{pS1} at T2"), "joint")], _joint_scheme(
                "Phosphorylation", f"{_STEP_0}\nsub_0(mod_0='on') >> sub_0(mod_0='off') @ kd\nenz_2() + "
                "sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc/(1+amount(subj_1))",
                "ka", "kd", "kc"), {}, {}, {"M": -1, "K": None}),
            # A phosphatase putting back the last row's change acts beside it: nothing undone, and
            # it is signed the other way (round twenty-one), on its own row's net rate.
            ([(("x: D inhibits RAF", "y: PP2A dephosphorylates MEK at S218",
                "p: RAF phosphorylates MEK at S218"), "joint")], _joint_scheme(
                "Phosphorylation", "enz_1() + sub_1(mod_1='on') >> enz_1() + sub_1(mod_1='off') @ "
                "kp\nenz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc/(1+amount(subj_0))",
                "kp", "kc"), {"inhibited_by": ["D"]}, {}, {"PP2A": 1}),
        ]],
    # round fifteen
    *[(rows, [definition], {"implied": implied, "derived": derived, "ways": ways})
      for rows, definition, implied, derived, ways in [
            # A control row on what the reaction takes, beside a state it turns on another agent:
            # signed by its own sign, not an input of that turn.
            ([(("x: X inhibits A", "r: A + B{activity:off} -> B{activity:on}"), "fold"),
              ("z: B{activity:on} becomes B{activity:off}", "mass_action")],
             _rate_of("Conversion", "k*subj_0", "k", based_on="mass_action"),
             {"inhibited_by": ["X"]}, {"inhibited_by_0": "activated_by"}, {}),
            # An input of a conversion turning the state keeps that turn.
            ([(("x: X inhibits EGFR", "a: EGFR{activity:off} becomes EGFR{activity:on}"), "fold")],
             _rate_of("PopulationTransition", "k/(1+subj_0)", "k", based_on="mass_action"),
             {"inhibited_by": ["X"]}, {}, {}),
            # A control step using up what the reaction takes composes into nothing: J holds
            # EGFR's inactive form, cetuximab and EGF signed by their total effect.
            ([(("x: CETUXIMAB inhibits EGFR", "a: EGF activates EGFR",
                "b: EGFR{activity:on} binds GRB2"), "joint")], _joint_scheme(
                "Complex", "subj_0() + obj_0(activity='active') >> subj_0() + "
                f"obj_0(activity='inactive') @ kx\n{_EGF_ON}\nmembers_0_2(activity='active', "
                "members_1_2=None) + members_1_2(members_0_2=None) | members_0_2(activity='active', "
                "members_1_2=1) % members_1_2(members_0_2=1) @ kf, kr", "kx", "ka", "kf", "kr"),
             {}, {}, {"CETUXIMAB": -1, "EGF": 1}),
            # A catalyst made and degraded beside a removal chain is no branch of it.
            ([(("x: D inhibits K", "p: K phosphorylates PX at S1", "d: PX{pS1} is degraded"),
               "joint")], _joint_scheme(
                "DecreaseAmount", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ "
                "ka/(1+amount(subj_0))\nsub_1(mod_1='on') >> sub_1(mod_1='off') @ kpp\nNone >> "
                "enz_1() @ ks\nenz_1() >> None @ kt\nobj_2() >> None @ kd", "ka", "kpp", "ks", "kt",
                "kd"), {"inhibited_by": ["D"]}, {}, {"K": None}),
            # A binding into a partner the next row writes neither bound nor free drives it no
            # way: no form asked of the import rule, and a drug binding its plain target signed by J alone.
            ([(("b: IKBA binds NFKB", "m: NFKB moves from cytoplasm to nucleus"), "joint")],
             _joint_scheme("Translocation", "members_0_0(members_1_0=None) + members_1_0("
                           "members_0_0=None) | members_0_0(members_1_0=1) % members_1_0("
                           "members_0_0=1) @ kf, kr\nagent_1(loc='cytoplasm') >> agent_1(loc="
                           "'nucleus') @ ki", "kf", "kr", "ki"), {}, {}, {"IKBA": None}),
            ([(("d: TRAMETINIB binds MEK", "a: MEK phosphorylates ERK at T185"), "fold")],
             _rate_of("Phosphorylation", "k/(1+members_0_0/K)", "k", "K"),
             {"modulated_by": ["TRAMETINIB"]}, {"modulated_by_0": "inhibited_by"}, {}),
        ]],
    # round sixteen
    *[(rows, [definition], {"implied": implied, "derived": derived})
      for rows, definition, implied, derived in [
            # A `|` line written product-first still makes the last row's claim with its subject.
            ([(("x: D inhibits E3", "p: E3 decreases X"), "joint")], _joint_scheme(
                "DecreaseAmount", "None | obj_1() @ ks, kd*amount(subj_1)/(1+amount(subj_0))", "ks",
                "kd"), {"inhibited_by": ["D"]}, {}),
            # A link driving no way is no way of its row: EGF drives SHC's phosphorylation through
            # the receptor's autophosphorylation, though that row writes EGFR unbound to EGF.
            ([(("b: EGF binds EGFR", "t: EGFR{!EGF} autophosphorylates at Y1068",
                "p: EGFR{pY1068} phosphorylates SHC at Y317"), "fold")],
             _rate_of("Phosphorylation", "k*members_0_0/(K+members_0_0)", "k", "K"),
             {"activated_by": ["EGF"]}, {}),
            # A bond to its own name is a homodimer's, not the binding of EGF.
            ([(("b: EGF binds EGFR", "p: EGFR{!EGFR} phosphorylates SHC at Y317"), "fold")],
             _rate_of("Phosphorylation", "k*members_0_0", "k"),
             {"modulated_by": ["EGF"]}, {"modulated_by_0": "activated_by"}),
            # The substrate's synthesis makes no form on the degradation's way: NUTLIN is read on
            # the ubiquitination, P53 held unmodified.
            ([(("x: NUTLIN inhibits MDM2", "d: MDM2 decreases P53"), "joint")], _joint_scheme(
                "DecreaseAmount", "obj_1(ub='n') >> obj_1(ub='y') @ ku*amount(subj_1)/(1+amount("
                "subj_0))\nobj_1(ub='y') >> None @ kd\nNone >> obj_1() @ ks", "ku", "kd", "ks"),
             {"inhibited_by": ["NUTLIN"]}, {}),
            # An autophosphorylating step's substrate degraded on a branch: two reactions.
            ([(("x: D inhibits PX", "a: PX autophosphorylates at S1",
                "b: PX{pS1} autophosphorylates at S2", "d: PX{pS1, pS2} is degraded"), "joint")],
             _joint_scheme("DecreaseAmount", "enz_1(S1='u') >> enz_1(S1='p') @ ka/(1+amount(subj_0))"
                           "\nenz_2(S1='p', S2='u') >> enz_2(S1='p', S2='p') @ kb\nobj_3() >> None "
                           "@ kd\nenz_1(S1='p', S2='u') >> None @ kx", "ka", "kb", "kd", "kx"),
             {"inhibited_by": ["D"]}, {"inhibited_by_0": "modulated_by"}),
            # An input of a row turning two molecules, one spent on the other, drives it both ways.
            ([(("x: X activates K", "r: K{activity:on} + C{activity:off} -> K{activity:off} + "
                "C{activity:on}"), "fold"), ("z: L activates K", "indra_default")],
             _rate_of("Conversion", "k*(1+subj_0)", "k", based_on="mass_action"),
             {"modulated_by": ["X"]}, {"modulated_by_0": "activated_by"}),
        ]],
    # round sixteen: a step's subject catalysing its own claim back too: J, its products absent,
    # sees the forward half alone, and X lowers inactive E as it rises.
    ([(("x: X inhibits E", "a: L inhibits E"), "joint")], [_joint_scheme(
        "Inhibition", "subj_0() + obj_0(activity='active') | subj_0() + obj_0(activity='inactive') "
        "@ kx, kxr\nsubj_1() + obj_1(activity='active') >> subj_1() + obj_1(activity='inactive') @ "
        "kl", "kx", "kxr", "kl")], {"ways": {"X": None}}),
    # round seventeen
    *[(rows, [definition], {"ways": ways}) for rows, definition, ways in [
            # X driving inactive E back however written: no one way J, the product absent, shows.
            ([(("x: X inhibits E", "a: L inhibits E"), "joint")], _joint_scheme(
                "Inhibition", "subj_0() + obj_0(activity='active') >> subj_0() + obj_0(activity="
                "'inactive') @ kx\nobj_0(activity='inactive') >> obj_0(activity='active') @ "
                "kxr*amount(subj_0)\nsubj_1() + obj_1(activity='active') >> subj_1() + obj_1("
                "activity='inactive') @ kl", "kx", "kxr", "kl"), {"X": None}),
            # A GEF catalysing the exchange both ways, before a GAP: no one way, not refused.
            ([(("g: SOS is a GEF for RAS", "a: NF1 is a GAP for RAS"), "joint")], _joint_scheme(
                "Gap", "gef_0() + ras_0(gtpbound='inactive') | gef_0() + ras_0(gtpbound='active') @ "
                "kf, kr\ngap_1() + ras_1(gtpbound='active') >> gap_1() + ras_1(gtpbound='inactive') "
                "@ kg", "kf", "kr", "kg"), {"SOS": None}),
            # A kinase catalysing its step both ways feeds the next phosphorylation: signed.
            ([(("r1: K phosphorylates S at S1", "r2: J phosphorylates S{pS1} at S2"), "joint")],
             _joint_scheme("Phosphorylation", "enz_0() + sub_0(mod_0='off') | enz_0() + sub_0("
                           "mod_0='on') @ ka, kb\nenz_1() + sub_1(mod_1='off') >> enz_1() + sub_1("
                           "mod_1='on') @ kc", "ka", "kb", "kc"), {"K": 1}),
            # A `|` line written product-first makes the claim a synthesis step feeds.
            ([(("b: TF increases FOS", "c: FOS phosphorylates S at S1"), "joint")], _joint_scheme(
                "Phosphorylation", "subj_0() >> subj_0() + obj_0() @ ks\nobj_0() >> None @ kd\n"
                "enz_1() + sub_1(mod_1='on') | enz_1() + sub_1(mod_1='off') @ kq, kc", "ks", "kd",
                "kq", "kc"), {"TF": 1}),
        ]],
    # round eighteen: a `|` line making the last row's claim product-first is turned round: D
    # read on the claim's own half.
    ([(("x: D inhibits K", "p: K phosphorylates S at S1"), "joint")], [_joint_scheme(
        "Phosphorylation", "enz_1() + sub_1(mod_1='on') | enz_1() + sub_1(mod_1='off') @ kq, "
        "kc/(1+amount(subj_0))", "kq", "kc")], {"implied": {"inhibited_by": ["D"]}, "derived": {}}),
    # round nineteen: what a step makes for a folded row is the chain's own, solved: RAF signed
    # through MEK's folded phosphorylation of ERK, MEK read written plain or bound to a scaffold.
    *[(rows, [_joint_scheme("Phosphorylation", _STEP_BACK_0 + f"sub_2(mod_2='off') >> sub_2(mod_2="
                            f"'on') @ kc*amount({read})\nsub_2(mod_2='on') >> sub_2(mod_2='off') @ "
                            "ke", "ka", "kd", "kc", "ke")], {"implied": {}, "ways": {"RAF": 1}})
      for rows, read in [
          ([(("r1: RAF phosphorylates MEK at S218", "r2: MEK{pS218} phosphorylates ERK at T185",
              "r3: ERK phosphorylates RSK at S380"), "joint")], "enz_1"),
          ([(("r1: RAF phosphorylates MEK at S218", "r2: MEK phosphorylates ERK at T185",
              "r3: ERK phosphorylates RSK at S380"), "joint")], "MEK(S218='p')"),
          ([(("r1: RAF phosphorylates MEK at S218", "r2: MEK{pS218} binds SCAF",
              "r3: SCAF{!MEK} phosphorylates ERK at T185"), "joint")], "MEK(S218='p')")]],
    # round nineteen: a control row feeds no row taking its object in no state it turns: PP1
    # signed alike whether X's row comes before M's or after.
    ([(("p: PP1 dephosphorylates K at S1", "x: X activates K", "k: M phosphorylates K at S1",
        "r: K{pS1} phosphorylates S at T2"), "joint")], [_joint_scheme(
        "Phosphorylation", "enz_0() + sub_0(mod_0='on') >> enz_0() + sub_0(mod_0='off') @ kp\n"
        "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kk\nenz_3() + sub_3(mod_3="
        "'off') >> enz_3() + sub_3(mod_3='on') @ kr*amount(subj_1)", "kp", "kk", "kr")],
     {"implied": {"activated_by": ["X"]}, "ways": {"PP1": -1, "M": 1}}),
    # round nineteen: an activation of RAS's activity before a GAP taking it active acts beside.
    ([(("x: SOS activates RAS", "a: NF1 is a GAP for RAS"), "joint")], [_joint_scheme(
        "Gap", "subj_0() + obj_0(activity='inactive') >> subj_0() + obj_0(activity='active') @ ka\n"
        "obj_0(activity='active') >> obj_0(activity='inactive') @ kd\ngap_1() + ras_1(activity="
        "'active', gtpbound='active') >> gap_1() + ras_1(activity='active', gtpbound='inactive') @ "
        "kl\nras_1(gtpbound='inactive') >> ras_1(gtpbound='active') @ kb", "ka", "kd", "kl", "kb")],
     {"ways": {"SOS": 1}}),
    # round nineteen: a step written product-first on a `|` line is turned round, as its
    # forward-first twin builds.
    ([(_RAF_MEK_ERK, "joint")], [_joint_scheme(
        "Phosphorylation", "enz_0() + sub_0(mod_0='on') | enz_0() + sub_0(mod_0='off') @ kd, ka\n"
        "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kb*amount(enz_0)",
        "kd", "ka", "kb")], {"ways": {"RAF": 1}}),
    # round nineteen: E written bound at its X site names X: a way back X drives so is X's.
    ([(("x: X inhibits E", "a: L inhibits E"), "joint")], [_joint_scheme(
        "Inhibition", "subj_0(obj_0=None) + obj_0(subj_0=None, activity='active') >> subj_0(obj_0="
        "None) + obj_0(subj_0=None, activity='inactive') @ kx\nsubj_1() + obj_1(activity='active') "
        ">> subj_1() + obj_1(activity='inactive') @ kl\nobj_1(activity='inactive') >> obj_1("
        "activity='active') @ kb\nsubj_0(obj_0=None) + obj_0(subj_0=None) | subj_0(obj_0=1) % "
        "obj_0(subj_0=1) @ kon, koff\nobj_1(subj_0=ANY, activity='inactive') >> obj_1(subj_0=ANY, "
        "activity='active') @ kr", "kx", "kl", "kb", "kon", "koff", "kr")], {"ways": {"X": None}}),
    # round twenty: a drug's step with its way back feeds a folded K read active: the way back
    # is no rule the folded row drives by.
    ([(("y: DRUG inhibits K", "x: K{activity:on} activates E", "p: E phosphorylates S at S1"),
       "joint")], [_joint_scheme(
        "Phosphorylation", "subj_0() + obj_0(activity='active') >> subj_0() + obj_0(activity="
        "'inactive') @ ky\nobj_0(activity='inactive') >> obj_0(activity='active') @ kyb\nenz_2() + "
        "sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc*amount(subj_1)\nsub_2(mod_2='on') "
        ">> sub_2(mod_2='off') @ ke", "ky", "kyb", "kc", "ke")], {"ways": {"DRUG": -1}}),
    # round twenty: RAF's line written product-first beside PP2A's row is turned round: its
    # forward half is PP2A's claim without PP2A in it.
    ([(("p: PP2A dephosphorylates MEK at S218", "a: RAF phosphorylates MEK at S218",
        "b: MEK{pS218} phosphorylates ERK at T185"), "joint")], [_joint_scheme(
        "Phosphorylation", "enz_0() + sub_0(mod_0='on') >> enz_0() + sub_0(mod_0='off') @ kp\n"
        "enz_1() + sub_1(mod_1='on') | enz_1() + sub_1(mod_1='off') @ kbw, ka\nenz_2() + sub_2("
        "mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc\nsub_2(mod_2='on') >> sub_2(mod_2='off')"
        " @ ke", "kp", "ka", "kbw", "kc", "ke")], {"ways": {"PP2A": -1, "RAF": 1}}),
    # round twenty-one: a phosphatase undoing a removal chain's step acts beside it, signed the
    # other way, the substrate written at the site or plain; on the rate path, an input.
    *[(rows, [definition], {"ways": ways}) for rows, definition, ways in [
        ([(("k: K phosphorylates S at S1", "p: P dephosphorylates S at S1", "d: S{pS1} is degraded"),
           "joint")], _joint_scheme(
            "DecreaseAmount", "enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ kk\n"
            "enz_1() + sub_1(mod_1='on') >> enz_1() + sub_1(mod_1='off') @ kp\nobj_2() >> None @ kd"
            "\nNone >> sub_0() @ ks", "kk", "kp", "kd", "ks"), {"K": 1, "P": -1}),
        ([(("k: K phosphorylates S at S1", "p: P dephosphorylates S at S1",
            "u: U ubiquitinates S{pS1} at K48", "d: S{ubK48} is degraded"), "joint")], _joint_scheme(
            "DecreaseAmount", "enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ kk\n"
            "enz_1() + sub_1(mod_1='on') >> enz_1() + sub_1(mod_1='off') @ kp\nenz_2() + sub_2(mod_2="
            "'off') >> enz_2() + sub_2(mod_2='on') @ ku\nobj_3() >> None @ kd\nNone >> sub_0() @ ks",
            "kk", "kp", "ku", "kd", "ks"), {"K": 1, "P": -1, "U": 1})]],
    ([(("k: K phosphorylates S at S1", "p: P dephosphorylates S at S1", "d: S{pS1} is degraded"),
       "fold")], [_rate_of("DecreaseAmount", "k/(1+enz_1)", "k")],
     {"implied": {"activated_by": ["K"], "inhibited_by": ["P"]}}),
    # round twenty-one: two folded rows after a step: MEK drives through ERK's folded row on.
    ([(("r1: RAF phosphorylates MEK at S218", "r2: MEK{pS218} phosphorylates ERK at T185",
        "r3: ERK{pT185} phosphorylates RSK at S380", "r4: RSK{pS380} phosphorylates S at S1"),
       "joint")], [_joint_scheme(
        "Phosphorylation", _STEP_BACK_0 + "sub_3(mod_3='off') >> sub_3(mod_3='on') @ kc*amount("
        "MEK(S218='p'))\nsub_3(mod_3='on') >> sub_3(mod_3='off') @ ke", "ka", "kd", "kc", "ke")],
     {"ways": {"RAF": 1}}),
    # round twenty-one: a control step before a step giving its object back feeds it only in a
    # state it turns: X activating TF before K phosphorylates it, as after.
    ([(("x: X activates TF", "k: K phosphorylates TF at S1",
        "a: TF{pS1} moves from cytoplasm to nucleus"), "joint")], [_joint_scheme(
        "Translocation", "subj_0() + obj_0(activity='inactive') >> subj_0() + obj_0(activity="
        "'active') @ kx\nobj_0(activity='active') >> obj_0(activity='inactive') @ kxd\nenz_1() + "
        "sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kk\nsub_1(mod_1='on') >> sub_1(mod_1="
        "'off') @ kkd\nagent_2(S1='p', activity='active', loc='cytoplasm') >> agent_2(S1='p', "
        "activity='active', loc='nucleus') @ km\nagent_2(loc='nucleus') >> agent_2(loc='cytoplasm') "
        "@ kb", "kx", "kxd", "kk", "kkd", "km", "kb")], {"ways": {"K": 1, "X": 1}}),
    # round twenty-three: a step feeding a binding that holds the last row's catalyst away is
    # reached through it, driving down: ERK read, unsigned, warned, no longer dropped.
    ([(("k: ERK phosphorylates P27 at T187", "b: P27{pT187} binds CDK2",
        "p: CDK2{~P27} phosphorylates RB at S807"), "joint")], [_joint_scheme(
        "Phosphorylation", "enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ kk\n"
        "sub_0(mod_0='on', members_1_1=None) >> sub_0(mod_0='off', members_1_1=None) @ kd\n"
        "members_0_1(members_1_1=None) + members_1_1(members_0_1=None) | members_0_1(members_1_1=1)"
        " % members_1_1(members_0_1=1) @ kf, kr\nenz_2() + sub_2(mod_2='off') >> enz_2() + sub_2("
        "mod_2='on') @ kc\nsub_2(mod_2='on') >> sub_2(mod_2='off') @ ke", "kk", "kd", "kf", "kr",
        "kc", "ke")], {"ways": {"ERK": None, "P27": None}}),
    # round twenty-three: a folded row on what an autophosphorylation makes is carried by it.
    ([(("a: K autophosphorylates at S5", "x: K{pS5} activates E", "p: E phosphorylates S at S1"),
       "joint")], [_joint_scheme(
        "Phosphorylation", "enz_0(S5='u') >> enz_0(S5='p') @ ka\nenz_0(S5='p') >> enz_0(S5='u') @ kd"
        "\nenz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc*amount(subj_1)\nsub_2("
        "mod_2='on') >> sub_2(mod_2='off') @ ke", "ka", "kd", "kc", "ke")], {"ways": {"K": 1}}),
    # round twenty-three: a folded phosphatase is a way back on the scheme path too: DUSP6 read
    # on MEK's step; PP2A read on RAF's, beside RAF's catalyst-making step.
    ([(("d: DUSP6 dephosphorylates ERK at T185", "m: MEK phosphorylates ERK at T185"), "joint")],
     [_joint_scheme("Phosphorylation", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on')"
                    " @ kc/(1+amount(enz_0)/K)", "kc", "K")], {"implied": {"inhibited_by": ["DUSP6"]}}),
    ([(("r1: RAF phosphorylates MEK at S218", "pp: PP2A dephosphorylates MEK at S218",
        "r2: MEK{pS218} phosphorylates ERK at T185"), "joint")], [_joint_scheme(
        "Phosphorylation", "enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ ka/(1+"
        "amount(enz_1)/K)\nsub_0(mod_0='on') >> sub_0(mod_0='off') @ kb\nenz_2() + sub_2(mod_2="
        "'off') >> enz_2() + sub_2(mod_2='on') @ kc", "ka", "K", "kb", "kc")],
     {"implied": {"inhibited_by": ["PP2A"]}, "ways": {"RAF": 1}}),
    # round twenty-three: a folded phosphatase drives by the rules of the row it undoes too.
    ([(("k: K phosphorylates P at S1", "p: P{pS1} dephosphorylates S at S2",
        "e: E phosphorylates S at S2"), "joint")], [_joint_scheme(
        "Phosphorylation", _STEP_BACK_0 + "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2="
        "'on') @ ke/(1+amount(enz_1)/K)", "ka", "kd", "ke", "K")], {"ways": {"K": -1}}),
    # round twenty-two: a phosphatase joined before the step it undoes acts beside it (Wnt).
    ([(("pp: PP2A dephosphorylates CTNNB1 at S33", "g: GSK3B phosphorylates CTNNB1 at S33",
        "u: BTRC ubiquitinates CTNNB1{pS33} at K19", "d: CTNNB1{ubK19} is degraded"), "joint")],
     [_joint_scheme("DecreaseAmount", "enz_0() + sub_0(mod_0='on') >> enz_0() + sub_0(mod_0='off') "
                    "@ kp\nenz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kg\nenz_2()"
                    " + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ ku\nobj_3() >> None @ kd"
                    "\nNone >> sub_1() @ ks", "kp", "kg", "ku", "kd", "ks")],
     {"ways": {"PP2A": -1, "GSK3B": 1, "BTRC": 1}}),
    # round twenty-two: a phosphatase undoing the last row is no product feedback on a rate.
    ([(("d: DUSP6 dephosphorylates ERK at T185", "m: MEK phosphorylates ERK at T185"), "fold")],
     [_rate_of("Phosphorylation", "k*enz_1/(1+enz_0/K)", "k", "K")],
     {"implied": {"inhibited_by": ["DUSP6"]}}),
    # round twenty-two: the faithful OKA is signed through the phosphatase it inhibits.
    ([_OKA_PP2A], [_joint_scheme(
        "Phosphorylation", _OKA_STEP + "enz_1(activity='active') + sub_1(mod_1='on') >> enz_1("
        "activity='active') + sub_1(mod_1='off') @ kp\nenz_2() + sub_2(mod_2='off') >> enz_2() + "
        "sub_2(mod_2='on') @ kc", "kx", "kxb", "kp", "kc")], {"ways": {"OKA": 1, "PP2A": 1}}),
    # round twenty-two: a folded row undoing another folds nothing away: USP7 read on MDM2's
    # step beside P53's synthesis, on the scheme path and the rate path.
    ([(("u: MDM2 ubiquitinates P53 at K48", "b: USP7 deubiquitinates P53 at K48",
        "d: P53{ubK48} is degraded"), "joint")], [_joint_scheme(
        "DecreaseAmount", "enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ ku/(1 + "
        "amount(enz_1)/Ki)\nobj_2() >> None @ kd\nNone >> sub_0() @ ks", "ku", "Ki", "kd", "ks")],
     {"implied": {"inhibited_by": ["USP7"]}}),
    ([(("u: MDM2 ubiquitinates P53 at K48", "b: USP7 deubiquitinates P53 at K48",
        "d: P53{ubK48} is degraded"), "fold"), ("l: P53 is produced", "indra_default")],
     [_rate_of("DecreaseAmount", "k*enz_0/(1+enz_1)", "k")],
     {"implied": {"activated_by": ["MDM2"], "inhibited_by": ["USP7"]}}),
    # round twenty-two: a row after a folded tier makes its claim without the catalyst that tier
    # changes, as the last row may: a step.
    ([(("a: RAF phosphorylates MEK at S218", "b: MEK{pS218} phosphorylates ERK at T185",
        "c: ERK{pT185} phosphorylates RSK at S380"), "joint")], [_joint_scheme(
        "Phosphorylation", "sub_1(mod_1='off') >> sub_1(mod_1='on') @ kb*amount(enz_0)\nsub_1("
        "mod_1='on') >> sub_1(mod_1='off') @ kd\nenz_2() + sub_2(mod_2='off') >> enz_2() + sub_2("
        "mod_2='on') @ kc", "kb", "kd", "kc")], {"implied": {"activated_by": ["RAF"]}}),
    # round twenty-one: another form of a step's subject is another input (K inactive).
    ([(("a: K{kinase:on} phosphorylates D at S1", "m: D{pS1} activates E",
        "x: K{kinase:off} inhibits E", "p: E phosphorylates S at S1"), "joint"),
      ("l: L activates K as kinase", "indra_default")], [_joint_scheme(
        "Phosphorylation", _STEP_BACK_0 + "enz_3() + sub_3(mod_3='off') >> enz_3() + sub_3(mod_3="
        "'on') @ kc*amount(subj_1)/(1+amount(subj_2))\nsub_3(mod_3='on') >> sub_3(mod_3='off') @ "
        "ke", "ka", "kd", "kc", "ke")], {"implied": {"inhibited_by": ["K"]}}),
    # round twenty: a step feeding no later row makes no input the chain's own: D stays signed.
    ([(("y: D inhibits E", "a: K phosphorylates D at S1", "p: E phosphorylates S at S1"),
       "joint")], [_joint_scheme(
        "Phosphorylation", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ ka\n"
        "sub_1(mod_1='on') >> sub_1(mod_1='off') @ kd\nenz_2() + sub_2(mod_2='off') >> enz_2() + "
        "sub_2(mod_2='on') @ kc/(1+amount(subj_0))\nsub_2(mod_2='on') >> sub_2(mod_2='off') @ ke",
        "ka", "kd", "kc", "ke")],
     {"implied": {"inhibited_by": ["D"]}}),
    # round twenty: E bound at a site the scheme names itself, where X binds it, names X too.
    ([(("x: X inhibits E", "a: L inhibits E"), "joint")], [_joint_scheme(
        "Inhibition", "subj_0(e=None)+obj_0(s=None, activity='active') >> subj_0(e=None)+obj_0("
        "s=None, activity='inactive') @ kx\nsubj_1()+obj_1(activity='active') >> subj_1()+obj_1("
        "activity='inactive') @ kl\nsubj_0(e=None)+obj_0(s=None) | subj_0(e=1)%obj_0(s=1) @ kon, "
        "koff\nobj_1(s=ANY, activity='inactive') >> obj_1(s=ANY, activity='active') @ kr", "kx",
        "kl", "kon", "koff", "kr")], {"ways": {"X": None}}),
    # round twenty: a binding row driving another no way keeps no row on the chain's way: X
    # signed alike whichever of L's binding and M's step comes first.
    *[([(rows, "fold")], [_rate_of("Phosphorylation", rate, "k")],
        {"implied": {"activated_by": ["X", "M"], "modulated_by": ["L"]}}) for rows, rate in [
        (("x: X activates K", "b: K{activity:on} binds L", "k: M phosphorylates K at S1",
          "r: K{pS1} phosphorylates S at T2"), "k*(1+subj_0)*members_1_1"),
        (("x: X activates K", "k: M phosphorylates K at S1", "b: K{activity:on} binds L",
          "r: K{pS1} phosphorylates S at T2"), "k*(1+subj_0)*members_1_2")]],
    # round eighteen: X bound to E is no driver of E's way back: a rule must name X. Signed.
    ([(("x: X inhibits E", "a: L inhibits E"), "joint")], [_joint_scheme(
        "Inhibition", "subj_0(e=None) + obj_0(x=None, activity='active') | subj_0(e=1) % obj_0(x=1, "
        "activity='active') @ kon, koff\nsubj_0(e=1) % obj_0(x=1, activity='active') >> subj_0("
        "e=None) + obj_0(x=None, activity='inactive') @ kc\nsubj_1() + obj_1(activity='active') >> "
        "subj_1() + obj_1(activity='inactive') @ kl\nobj_1(activity='inactive') >> obj_1(activity="
        "'active') @ kb", "kon", "koff", "kc", "kl", "kb")], {"ways": {"X": 1}}),
    # round eighteen: a step subject's every form drives the turned state, as J reads them all.
    ([(("x: X{pS5} inhibits E", "a: L inhibits E"), "joint")], [_joint_scheme(
        "Inhibition", "subj_0()+obj_0(activity='active') >> subj_0()+obj_0(activity='inactive') @ "
        "kx\nX(S5='u') >> X(S5='p') @ kp\nX(S5='p') >> X(S5='u') @ kq\nsubj_1()+obj_1(activity="
        "'active') >> subj_1()+obj_1(activity='inactive') @ kl\nX(S5='u')+obj_1(activity="
        "'inactive') >> X(S5='u')+obj_1(activity='active') @ kb", "kx", "kp", "kq", "kl", "kb")],
     {"ways": {"X": None}}),
    # round seventeen: a `|` line making the last row's claim product-first, fed by a step.
    ([(("b: TF increases E3", "p: E3 decreases X"), "joint")], [_joint_scheme(
        "DecreaseAmount", "subj_0() >> subj_0() + obj_0() @ ks\nobj_0() >> None @ kd\nNone | "
        "obj_1() @ ksx, kdx*amount(subj_1)", "ks", "kd", "ksx", "kdx")], {}),
    # round seventeen: P53 held as it is made new, though a deubiquitinase makes it too.
    ([(("x: NUTLIN inhibits MDM2", "d: MDM2 decreases P53"), "joint")], [_joint_scheme(
        "DecreaseAmount", "obj_1(ub='n') | obj_1(ub='y') @ ku*amount(subj_1)/(1+amount(subj_0)), "
        "kdub\nobj_1(ub='y') >> None @ kd\nNone >> obj_1() @ ks", "ku", "kdub", "kd", "ks")],
     {"implied": {"inhibited_by": ["NUTLIN"]}, "derived": {}}),
    # round seventeen: a catalyst written on both sides turns nothing: X acts on C's turn alone.
    ([(("x: X inhibits C", "r: K{activity:on} + C{activity:off} -> K{activity:on} + "
        "C{activity:on}"), "fold"), ("z: L activates K", "indra_default")],
     [_rate_of("Conversion", "k/(1+subj_0)", "k", based_on="mass_action")],
     {"implied": {"inhibited_by": ["X"]}, "derived": {}}),
    # round seventeen: a binding's catalyst link written both ways is both ways, not no way.
    ([(("b: X binds K binds Y", "q: K{!X, !Y} phosphorylates S at S1",
        "p: K{!X, ~Y} phosphorylates S{pS1} at S2"), "fold")],
     [_rate_of("Phosphorylation", "k*members_2_0", "k")],
     {"implied": {"modulated_by": ["Y"]}, "derived": {"modulated_by_0": "activated_by"}}),
])
def test_a_chain_builds_as_a_fuzz_round_found_it_should(rows, definitions, expect):
    """Its last row records the inputs ``implied``, the kinds ``derived`` and the readings' ``ways``
    each case gives: where the step's own reading was refused, the chain's net rate signs the step's
    subject by its total effect; where that is nil or has no closed form, its direct effect on the
    rows' own net rates does."""
    emissions = _build(rows, *definitions)
    if expect:
        end = _end(emissions)
        seen = {"implied": _kinds(end), "derived": end.derived,
                "ways": {r["agent"]: r["way"] for r in (end.rate or {}).get("coefficients", ())}}
        assert {k: seen[k] for k in expect} == expect


def test_a_step_driving_the_reaction_both_ways_commits():
    """Round fifteen: a step subject recorded with no way (both ways along the chain) crashed the
    commit's reversal check, which negated its missing sign. Round sixteen: its warning said the net
    rate, never read for it, could not be shown to move."""
    from petab_mcp.operations import refuse_reversed_chains, regulator_warning

    rows = [(("a: K phosphorylates M at S1", "b: M{pS1} inhibits E",
              "p: E phosphorylates M{pS1} at T2"), "joint")]
    record = _record(rows, _joint_scheme(
        "Phosphorylation", f"{_STEP_0}\nsub_0(mod_0='on') >> sub_0(mod_0='off') @ kd\nenz_2() + "
        "sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ kc/(1+amount(subj_1))", "ka", "kd", "kc"))
    signed, failed, _ = regulation.resign(record, _Problem([_parameter("x", 1e-3, 1.0)]))
    assert failed == []
    refuse_reversed_chains(signed)
    assert "is given no one way on the reaction of row 'p', so that is not checked" in (
        regulator_warning(record, None))
