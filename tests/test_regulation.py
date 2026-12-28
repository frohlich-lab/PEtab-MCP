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
from contextlib import nullcontext
from itertools import permutations
from functools import partial

import pandas as pd
import pysb
import numpy as np
import pytest
import sympy
from indra.assemblers.pysb import assembler as pysb_assembler, base_agents, sites
from indra.statements import (
    Activation, ActivityCondition, Agent, BoundCondition, ModCondition, MutCondition,
    stmts_from_json,
)

from laws import said, scheme_for, with_scheme
from petab_mcp import mechanisms as M
from petab_mcp import constraints, influence, notation, problem_sbml, regulation
from petab_mcp.errors import MechanismError, ModelUpdateError
from petab_mcp.operations import bound_rows
from petab_mcp.provenance import binding_of
from petab_mcp.statements import (
    JOIN, _REACTIONS, REGULATOR_NAME, Composed, taken_and_made, with_defaults,
)


def _library(definitions) -> dict:
    library = dict(M.REGISTRY)
    for definition in definitions:
        library[(definition["statement_type"], definition["policy"])] = M.written(definition)
    return library


def _row(row) -> dict:
    return notation.parse(row) if isinstance(row, str) else row


def _ground(agent: Agent) -> None:
    """``agent`` and what it is bound to, each with an identifier, its name."""
    agent.db_refs = {"HGNC": agent.name}
    for bound in agent.bound_conditions:
        _ground(bound.agent)


def _built(rows: list, *definitions: dict, times=None, seeds=(), grounded=False
           ) -> tuple[list[dict], list]:
    """``rows`` built with ``definitions`` written and ``seeds``, ``time`` over ``times``, each
    agent with an identifier where ``grounded``: the rows as `make_changes` reads them, and their
    emissions. Each is a row and its binding; rows given as
    a tuple are joined under it (``x0+p``), and a definition for the type of their last row is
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
        if len(types) > 1:
            stmts = stmts_from_json([with_defaults(_row(r)["statement"]) for r in joined])
            definitions = [with_scheme(d, stmts) if "rate" in d and (
                d["statement_type"], d["policy"]) == (JOIN.join(types), policy) else d
                for d in definitions]
    library = _library(definitions)
    parsed = bound_rows(lines, bindings, library)
    for row in parsed:
        row["statement"] = with_defaults(row["statement"])
    stmts = stmts_from_json([row["statement"] for row in parsed])
    for agent in [*(a for s in stmts for a in s.real_agent_list()), *(a for _, a, _ in seeds)
                  ] if grounded else ():
        _ground(agent)
    _, emissions = problem_sbml.to_antimony(
        [(s, row["policy"], row["prefix"], row.get("parameters"), row.get("joint"))
         for s, row in zip(stmts, parsed)],
        {}, library, times=times, seeds=list(seeds),
    )
    return parsed, emissions


def _build(rows: list, *definitions: dict, times=None, seeds=(), grounded=False):
    """:func:`_built`'s emissions, one moving against its chain with what its reaction takes refused,
    as `make_changes` refuses it on a version's bounds (`operations.refuse_reversed_chains`)."""
    emissions = _built(rows, *definitions, times=times, seeds=seeds, grounded=grounded)[1]
    for reading in (r for e in emissions for r in (e.rate or {}).get("coefficients", ())):
        if reading["way"] == -reading["want"]:
            raise MechanismError(regulation.against(reading))
    return emissions


#: The verb of the control row that implies each kind of input.
_VERB = {"inhibited": "inhibits", "activated": "activates"}


def _regulated(row: str, binding: str, on: str, *regulators: tuple[str, str]) -> tuple:
    """``row``, which acts by or takes ``on`` active, under ``binding``, joined after a control row
    of ``on`` for each of ``regulators`` (``("inhibited", "D")``, rows ``x0``, ``x1``...): inputs
    its rate reads by role (``subj``, or ``subj_0``... for several)."""
    controls = (f"x{i}: {name} {_VERB[kind]} {on}" for i, (kind, name) in enumerate(regulators))
    active = re.sub(rf"\b{on}\b", f"{on}{{activity:on}}", row, count=1) if regulators else row
    return (*controls, active), binding


def _scheme(stmt_type: str, scheme: str, *parameters: str, policy: str = "written") -> dict:
    return {"statement_type": stmt_type, "policy": policy, "scheme": scheme,
            "parameters": list(parameters)}


def _rate(rate: str, *parameters: str, stmt_type="Phosphorylation"):
    return {"statement_type": stmt_type, "policy": "written", "rate": rate,
            "parameters": list(parameters)}


def _flow(rate: str, *parameters: str, policy: str) -> dict:
    return _rate(rate, *parameters, stmt_type="PopulationTransition") | {"policy": policy}


def _phospho(*regulators: tuple[str, str]) -> tuple:
    """MEK phosphorylating ERK, joined after a control row of ERK for each of ``regulators``, bound
    to the mechanism written as `written`."""
    return _regulated("p: MEK phosphorylates ERK at T202", "written", "ERK", *regulators)


#: D phosphorylating MEK and dephosphorylating it again before MEK phosphorylates ERK: it makes the
#: catalyst and takes it away, so the chain implies `modulated by D`, read as `enz_0`.
_MODULATED = (("a: D phosphorylates MEK at S218", "b: D dephosphorylates MEK at S218",
               "p: MEK{pS218} phosphorylates ERK at T202"), "written")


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
    """A rate reading PTEN phosphorylated, where nothing phosphorylates PTEN, reads nothing."""
    with pytest.raises(MechanismError, match=r"reads `amount\(PTEN\(S380='p'\)\)`, but nothing in "
                       r"the model forms it, .* declare it present in `seeds`"):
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
        # The chain says sorafenib lowers RAF's rate; a rate rising with it is recorded so.
        ("k*subj_0/(Ki + subj_0)", {"inhibited_by_0": "activated_by"}),
    ],
)
def test_a_chain_folded_into_a_rate_is_signed_as_the_regulator_it_implies(rate, derived):
    """"sorafenib inhibits RAF" folded into "RAF phosphorylates MEK" is "inhibited by sorafenib"
    on the row the binding is kept on, signed on its net rate, and only there."""
    stmts = stmts_from_json([with_defaults(s) for s in (_SORAFENIB_RAF, _RAF_MEK)])
    library = _library([with_scheme(
        {"statement_type": "Inhibition+Phosphorylation", "policy": "fold", "rate": rate,
         "parameters": [p for p in ("k", "Ki") if p in rate]}, stmts)])
    _, (e1, e2) = problem_sbml.to_antimony(
        [(s, "fold", p, None, "r1+r2") for s, p in zip(stmts, ("r1", "r2"))], {}, library
    )
    assert (e1.implied, e1.derived, e1.rate) == ({}, {}, {})
    assert [a["name"] for a in e2.implied["inhibited_by"]] == ["sorafenib"]
    assert e2.steps == ("r2",)
    assert e2.derived == derived and e2.rate["regulators"]["inhibited_by_0"]


def _chain(stmts: list[dict], rate: str, *, lone: tuple = (), entities=None,
           seeds=(), text=False, targets=(), scheme=None):
    """``stmts`` as rows r1, r2... under one joint binding of a written ``rate``, that of their
    reaction added up or the ``scheme`` written, each of ``lone``
    a row bound alone after them, built by `make_changes`'s builder with ``seeds`` and the
    condition ``targets``: the emissions, or the Antimony where ``text``."""
    stype = JOIN.join(s["type"] for s in stmts)
    parsed = stmts_from_json([with_defaults(s) for s in [*stmts, *lone]])
    library = _library([{"statement_type": stype, "policy": "fold",
                         "scheme": scheme or scheme_for(parsed[:len(stmts)], rate),
                         "parameters": [p for p in ("k", "K") if p in rate]}])
    key = JOIN.join(f"r{i + 1}" for i in range(len(stmts)))
    rows = [(s, "fold", f"r{i + 1}", None, key) for i, s in enumerate(parsed[:len(stmts)])]
    rows += [(s, "indra_default", f"l{i + 1}") for i, s in enumerate(parsed[len(stmts):])]
    return problem_sbml.to_antimony(rows, entities or {}, library, seeds=list(seeds),
                                    targets=frozenset(targets))[0 if text else 1]


_A_B = {"type": "Conversion", "obj_from": [{"name": "A"}], "obj_to": [{"name": "B"}]}
_DUAL = [{"type": "Phosphorylation", "enz": {"name": "MEK"}, "sub": {"name": "ERK", "mods": mods},
          "residue": r, "position": n} for r, n, mods in (
    ("T", "185", []), ("Y", "187", [{"mod_type": "phosphorylation", "residue": "T",
                                     "position": "185"}]))]
_B_C = {"type": "Conversion", "obj_from": [{"name": "B"}], "obj_to": [{"name": "C"}]}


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
          {"type": "Phosphorylation", "enz": {"name": "MEK"}, "sub": {"name": "ERK", "mods": [
              {"mod_type": "phosphorylation", "residue": "T", "position": "185"}]},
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


@pytest.mark.parametrize("extra", [
    {"lone": ({"type": "DecreaseAmount", "obj": {"name": "E"}},)},
    *({"seeds": [("E", Agent("E"), amount)], "targets": ["dose"]} for amount in ("2*dose", "dose")),
    {"entities": {"dose": Agent("E")}, "targets": ["dose"]},
    {"seeds": [("Ep", Agent("E", mods=[ModCondition("phosphorylation", "S", "9")]), 1.0)]},
    {"seeds": [("XE", Agent("X", bound_conditions=[BoundCondition(Agent("E"))]), 1.0)]},
])
def test_what_else_the_model_does_with_a_steps_enzyme_is_no_claim_of_the_binding(extra):
    """A step's enzyme may be left to the constant, whatever makes, varies or takes it away."""
    _chain(_ACT_CONV, "k*subj_0", **extra)


@pytest.mark.parametrize("read, kinds", [
    ("k*amount(subj_0)", ["E"]), ("k*amount(subj_1)", ["K"]), ("k", []),
    ("k*amount(subj_0)*amount(subj_1)", ["E", "K"])])
@pytest.mark.parametrize("apart", [(), ("q: Q increases E",), ("q: Q increases K",)])
def test_a_binding_builds_alike_whatever_stands_apart(read, kinds, apart):
    """`i` and `a` are each a step, their enzymes read or not, whatever changes them elsewhere."""
    end = _end(_build(
        [(("i: A -> B by E", "a: B -> C by K"), "fold"), *((r, "indra_default") for r in apart)],
        _scheme("Conversion", f"A() >> C() @ {read}", "k", policy="fold")))
    assert end.steps == ("i", "a") and _kinds(end) == ({"activated_by": kinds} if kinds else {})


def test_a_readout_of_a_folded_form_names_the_row_making_it():
    with pytest.raises(ModelUpdateError, match=r"Readout 'b' reads what row 'r1' makes, folded "
                       r"into binding 'r1\+r2': bind 'r1' in a binding of its own too"):
        _chain([_A_B, _B_C], "k", entities={"b": Agent("B")})


_P9 = [ModCondition("phosphorylation", "S", "9")]


def test_a_seed_meets_a_chain_however_many_seeds_the_server_adds():
    """round thirty-one R1: a monomer nothing seeds (A and B, each made by a way of `A <-> B`)
    made the server seed it and check the chain again on its seeds alone, refusing the `K{pS9}`
    a seed declares."""
    rows, definitions = _folded(("x: D inhibits K", "p: K{pS9} phosphorylates S at S1"),
                                "k*enz/(1+subj_0)")
    iso = {"statement_type": "Conversion", "policy": "iso",
           "scheme": "obj_from() | obj_to() @ kf, kr", "parameters": ["kf", "kr"]}
    _build([*rows, ("c: A -> B", "iso")], *definitions, iso,
           seeds=[("Kp", Agent("K", mods=_P9), 1.0)])


def test_a_read_amount_may_be_seeded_from_the_conditions():
    """review of round thirty-one, M18: M, read by its role and taken away by a folded row, is no
    constant a seed must not vary."""
    rows = [_row(r)["statement"] for r in ("d: X decreases M", "p: M phosphorylates E at S1")]
    _chain(rows, "k*enz_1/(1+subj_0)", seeds=[("M", Agent("M"), "dose")], targets=["dose"])


def _fold(stmt_type: str, rate: str = "k", **more) -> dict:
    return {"statement_type": stmt_type, "policy": "fold", "rate": rate, "parameters": ["k"],
            **more}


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
    _build(rows, _fold("Phosphorylation", "k*enz_0"))


def test_a_seed_written_without_a_location_is_at_its_default_one():
    """ERK seeded in the cytoplasm, its default location, is what the composite of its move and
    its phosphorylation in the nucleus takes, not the form the move folds away."""
    _chain([{"type": "Translocation", "agent": {"name": "ERK"}, "from_location": "cytoplasm",
             "to_location": "nucleus"},
            {"type": "Phosphorylation", "enz": {"name": "MEK"},
             "sub": {"name": "ERK", "location": "nucleus"}, "residue": "T", "position": "202"}],
           "k", seeds=[("ERK", Agent("ERK"), 1.0)])


def test_an_inhibitor_of_what_the_last_row_takes_is_signed_on_its_rate():
    """"D0 inhibits A" folded into "A becomes B" composes nothing: D0 is an inhibitor of A's
    transition, signed on its net rate."""
    pop = {"type": "PopulationTransition", "source": {"name": "A"}, "target": {"name": "B"}}
    pop["source"]["activity"] = {"activity_type": "activity", "is_active": True}
    *_, end = _chain([{"type": "Inhibition", "subj": {"name": "D0"}, "obj": {"name": "A"},
                       "obj_activity": "activity"}, pop], "k/(1 + subj_0/K)")
    assert {k: [a["name"] for a in v] for k, v in end.implied.items()} == {"inhibited_by": ["D0"]}
    assert end.derived == {}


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
    library = _library([{"statement_type": "Conversion+Conversion", "policy": "f",
                         "scheme": "obj_from_0() >> obj_to_1() @ k", "parameters": ["k"]}])
    conv = [{"type": "Conversion", "obj_from": [{"name": a}], "obj_to": [{"name": b}]}
            for a, b in (("A", "X"), ("X", "B"), ("B", "X"), ("X", "A"))]
    stmts = stmts_from_json([with_defaults(c) for c in conv])
    problem_sbml.to_antimony(
        [(s, "f", p, None, "a+b" if p in "ab" else "c+d") for s, p in zip(stmts, "abcd")], {},
        library)


@pytest.mark.parametrize("other, rate", [
    (("y: Y binds MEK", "q: MEK{!Y} phosphorylates Q at S1"), "k*members_0_0"),
    (("t: T increases MEK", "q: MEK phosphorylates Q at S1"), "k*subj_0")])
def test_a_binding_beside_one_folding_its_catalyst_out_builds(other, rate):
    """RAF -> MEK -> ERK folds MEK out of its rule, read nowhere; a binding whose folded row
    changes MEK's amount is judged on its own rows."""
    _build([(("r: RAF phosphorylates MEK at S218", "m: MEK{pS218} phosphorylates ERK at T185"),
             "fold"), (other, "fold2")], _rate_of("Phosphorylation", "k*enz_0", "k"),
           _rate_of("Phosphorylation", rate, "k", policy="fold2"))


def test_a_joint_scheme_reads_a_list_role_by_agent_then_statement():
    M.written({"statement_type": "Inhibition+Conversion", "policy": "f", "parameters": ["k", "K"],
               "scheme": "obj_from_0_1() >> obj_to_0_1() @ k/(1 + amount(subj_0)/K)/(K + "
                         "amount(obj_from_0_1))"})


def test_a_binding_folded_with_nothing_read_leaves_nothing_driving_it():
    with pytest.raises(MechanismError, match=r"row 'r1' folds into its rate with "
                                             r"nothing carrying its effect"):
        _chain([{"type": "Complex", "members": [{"name": "EGF"}, {"name": "EGFR"}]},
                {"type": "Phosphorylation", "enz": {"name": "EGFR", "bound_conditions": [
                    {"agent": {"name": "EGF"}, "is_bound": True}]}, "sub": {"name": "S"},
                 "residue": "Y", "position": "5"}], "k")


@pytest.mark.parametrize("rate, implied", [("k", {}), ("k*subj", {"activated_by": ["E"]})])
def test_a_step_composed_into_a_removal_removes_what_the_step_took(rate, implied):
    """`A -> B by E` folded into "B is degraded" is E removing A: the composite takes A away, and E,
    a step's catalyst, is left to the constant or read."""
    *_, end = _chain([{"type": "Conversion", "subj": {"name": "E"}, "obj_from": [{"name": "A"}],
                       "obj_to": [{"name": "B"}]}, {"type": "DecreaseAmount", "obj": {"name": "B"}}],
                     rate)
    assert [(a["name"], e) for a, e in end.reaction["makes"]] == [("A", -1)]
    assert {k: [a["name"] for a in v] for k, v in end.implied.items()} == implied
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
    """The chain is signed on the rules as written, before any reduction."""
    seen = []
    record = regulation.record

    def spy(model, *args, **kwargs):
        seen.append({str(r.rule_expression) for r in model.rules})
        return record(model, *args, **kwargs)

    monkeypatch.setattr(regulation, "record", spy)
    *_, end = _chain([_RAF_MEK, {"type": "Phosphorylation", "enz": Agent("MEK", mods=[
        ModCondition("phosphorylation", "S", "218")]).to_json(),
                                 "sub": {"name": "ERK"}, "residue": "T", "position": "185"}],
                     "k*enz_0")
    assert seen == [{"ERK(T185='u') >> ERK(T185='p')"}]
    assert end.rate["regulators"]["activated_by_0"]


def test_a_binding_reads_no_name_the_model_builds():
    library = _library([])
    with pytest.raises(MechanismError, match=r"binds 'conv_k' over '__s1', a name the model builds"):
        problem_sbml.to_antimony(
            [(stmts_from_json([with_defaults({"type": "PopulationTransition",
                                              "source": {"name": "A"},
                                              "target": {"name": "B"}})])[0],
              "mass_action", "conv", {"k": "kk*__s1"})], {}, library)


def test_a_rate_may_read_what_its_chain_folds_away():
    """B of A -> B -> C, read by the rate, starts as any molecule no rule makes does."""
    assert _kinds(_end(_chain([_A_B, _B_C], "k*obj_to_0_0"))) == {"activated_by": ["B"]}


def test_what_only_folded_rows_name_is_no_species():
    """B of A -> B -> C is formed nowhere, so it is not seeded to sit inert."""
    library = _library([{"statement_type": "Conversion+Conversion", "policy": "fold",
                         "scheme": "obj_from_0() >> obj_to_1() @ k", "parameters": ["k"]}])
    stmts = stmts_from_json([with_defaults(c) for c in (_A_B, _B_C)])
    antimony, _ = problem_sbml.to_antimony(
        [(s, "fold", p, None, "r1+r2") for s, p in zip(stmts, ("r1", "r2"))], {}, library)
    assert "B_init" not in antimony and "A_init" in antimony


def test_a_chain_input_nothing_forms_is_refused_pointing_at_the_folded_rows():
    """The row it drives states no regulator to leave out: the input is the folded row's."""
    library = _library([{"statement_type": "Inhibition+Phosphorylation", "policy": "fold",
                         "scheme": "sub(mod_1='off') >> sub(mod_1='on') @ k/(1 + amount(subj)/Ki)",
                         "parameters": ["k", "Ki"]}])
    phospho = {"mod_type": "phosphorylation", "residue": "S", "position": "1", "is_modified": True}
    upstream = _SORAFENIB_RAF | {"subj": {"name": "sorafenib", "mods": [phospho]}}
    stmts = stmts_from_json([with_defaults(s) for s in (upstream, _RAF_MEK)])
    with pytest.raises(MechanismError, match=r"reads `amount\(sorafenib\(S1='p'\)\)`, but nothing"):
        problem_sbml.to_antimony(
            [(s, "fold", p, None, "r1+r2") for s, p in zip(stmts, ("r1", "r2"))], {}, library
        )


# ------------------------------------------------------------------------------- large rates
#: lucarelli's gexpr13: TF increasing SKI, joined after S2, S3, S4 and S5 acting on TF, read as
#: `subj_0`... `subj_3`, and its rate of synthesis, S2's term spliced in as ``{inhibition}``.
_SKI = _regulated("g: TF increases SKI", "written", "TF", ("inhibited", "S2"), ("activated", "S3"),
                  ("activated", "S4"), ("inhibited", "S5"))
_GEXPR13 = (
    "kd*(1 + a34*subj_1/(H34 + subj_1) + "
    "a24*subj_2/(H24 + subj_2)){inhibition}/"
    "(1 + rho3*subj_3/(H3 + subj_3) + "
    "rhoD*(subj_2 + subj_1)/(HD + subj_2 + subj_1) + rL)"
)


def _gexpr13(inhibition: str) -> dict:
    names = "kd a34 a24 rho2 rho3 rhoD rL H2 H3 H24 H34 HD".split()
    return _rate(_GEXPR13.format(inhibition=inhibition), *names, stmt_type="IncreaseAmount")


def test_a_large_rate_is_signed_in_bounded_time():
    """sweep-55max's lucarelli gexpr13 did not return from `written` in 20 minutes: an unused
    placeholder role read as an intermediate, and the linearity test expanded the whole rate in
    it. Now it is signed factor by factor."""
    start = time.monotonic()
    _build([_SKI], _gexpr13("*(1 - rho2*subj_0/(H2 + subj_0))"))
    assert time.monotonic() - start < 60


# ------------------------------------------------------------------------------- every type
def _types():
    from petab_mcp.schemes import ABSTRACT

    # GtpActivation is a type no row can be written as.
    return sorted({t for t, _ in M.REGISTRY} - ABSTRACT - {"ActiveForm", "GtpActivation"})


@pytest.mark.parametrize("stmt_type", [t for t in _types() if t != "Complex"])  # a `|`: no rate
def test_every_type_has_a_net_rate_sped_by_an_activator(stmt_type):
    """review of #128: Activation, Inhibition, Gef, Gap and the self-modifications had no reaction
    in the statement's table, so an honest activator was refused. Every type a row may use names
    what it consumes and makes; each builds its library entry's reaction, sped by an activator (X's
    control row of its catalyst, else of what it takes, joined before it)."""
    from indra.statements import Agent, Complex, get_statement_by_name

    from petab_mcp.constraints import _subject
    from petab_mcp.schemes import placeholder
    from petab_mcp.statements import taken_and_made

    assert any(cls in _REACTIONS for cls in get_statement_by_name(stmt_type).__mro__)
    stmt = placeholder(stmt_type)
    definition = {"statement_type": f"Activation{JOIN}{stmt_type}", "policy": "written",
                  "rate": "k*subj_0", "parameters": ["k"]}
    if (driven := _subject(stmt)) is None:
        driven = taken_and_made(stmt)[0][0]
        for agent in stmt.real_agent_list():
            if agent.name == driven.name:
                agent.activity = ActivityCondition("activity", True)
    library = dict(M.REGISTRY)
    control = Activation(Agent("X"), Agent(driven.name))
    library[(definition["statement_type"], "written")] = M.written(
        with_scheme(definition, (control, stmt)))
    rows = [(control, "written", "x", None, "x+r"), (stmt, "written", "r", None, "x+r")]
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
        rate, *names, stmt_type="PopulationTransition"))
    assert {k: [a["name"] for a in v] for k, v in emission.implied.items()} == implied
    assert emission.derived == derived


def test_overlapping_patterns_of_one_agent_claim_no_direction():
    """review of #128, b_overlap: D phosphorylated and D in all its forms share a species, which
    activates A and inhibits it."""
    *_, emission = _build(
        [("k: K phosphorylates D at S10", "indra_default"),
         _regulated("r: A becomes B", "two", "A", ("activated", "D{pS10}"), ("inhibited", "D"))],
        _flow("k*(1 + subj_0)/(1 + 2*subj_1)", "k", policy="two"),
    )
    assert {k: [x["name"] for x in v] for k, v in emission.implied.items()} == {
        "modulated_by": ["D", "D"]}
    assert emission.derived == {}


def test_a_large_rate_signs_each_input_in_bounded_time():
    """gexpr13's four inputs each get their sign, factor by factor, in bounded time; one the rate
    does not provably move one way is unsigned."""
    signed = {"activated_by_0": "modulated_by", "activated_by_1": "modulated_by"}
    for inhibition, derived in [
        # 1 - rho2*X/(H2 + X) turns negative for rho2 > 1, and J with it: no input of it is given a
        # direction.
        ("*(1 - rho2*subj_0/(H2 + subj_0))",
         signed | {"inhibited_by_0": "modulated_by", "inhibited_by_1": "modulated_by"}),
        # Kept positive, J falls with S2 and S5, each only in the denominator; S3 and S4, in the
        # numerator and the denominator both, are unsigned.
        ("/(1 + rho2*subj_0/(H2 + subj_0))", signed),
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
                     _flow("k*(1 + a*subj)", "k", "a", policy="lin"))
    problem = _Problem([_parameter("x0_conv_k", 1e-3, 1e3, scale="log10"), a])
    signed, failed, _ = regulation.resign(record, problem)
    assert failed == []
    assert signed["rows"][-1]["emission"]["derived"] == derived


def test_a_condition_input_and_time_are_signed_on_their_ranges():
    """A condition input ranges over the values its conditions set and the model's own, `time`
    over the problem's experiments: `k*(1 + (dose - 1)*C)` activates for doses of at least 1, not
    for 0.5."""
    definition = _flow("k*(1 + d*subj)", "k", "d", policy="dosed")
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
    record = _record([_phospho(("inhibited", "I"))], _rate("kc/(1 + subj/Ki)", "kc", "Ki"))
    rate = regulation.restored(record["rows"][-1]["emission"]["rate"])
    assert regulation.direction(rate, "inhibited_by_0") == -1
    assert set(rate.parameters.values()) == {"x0_p_kc", "x0_p_Ki"}


def test_a_net_rate_that_does_not_read_back_claims_no_direction_and_is_counted():
    """A sign that breaks is no crash: the regulator is recorded as modulated, the row counted."""
    record = _record([_conv("inh", "inhibited")],
                     _flow("k*K/(K + subj)", "k", "K", policy="inh"))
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
                     _flow("k*K/(K + subj)", "k", "K", policy="inh"))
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
    definition = _flow("k*(1 + d*subj)", "k", "d", policy="dosed")
    record = _record([_conv('dosed d="dose - 1"')], definition)
    problem = _Problem(
        [_parameter("x0_conv_k", 1e-3, 1e3, scale="log10"),
         _parameter("dose", 2.0, 2.0, estimate=0, nominal=2.0)],
        [{"conditionId": f"c{i}", "targetId": "dose", "targetValue": d} for i, d in enumerate((0.5, 2.0))],
    )
    signed, _, _ = regulation.resign(record, problem)
    assert signed["rows"][-1]["emission"]["derived"] == {"activated_by_0": "modulated_by"}


def test_the_warning_says_when_a_kind_is_back():
    """review of #128: a bound edit that brought back the kind implied said nothing."""
    from petab_mcp.operations import regulator_warning

    signed = _record([_conv("lin")],
                     _flow("k*(1 + a*subj)", "k", "a", policy="lin"))
    earlier = json.loads(json.dumps(signed))
    earlier["rows"][-1]["emission"]["derived"] = {"activated_by_0": "modulated_by"}
    assert regulator_warning(signed, earlier) == (
        "`x0+conv`: its rate shows `activated by C` again, as its rows give it.")


@pytest.mark.parametrize("b, derived", [("-2", {}), ("2", {"inhibited_by_0": "activated_by"})])
def test_a_pinned_constant_is_signed_as_its_value(b, derived):
    """review of #128, a_e2e_pin: `k*exp(b*C)` with `b=-2` was signed with `b` positive, so a
    correct `inhibited by C` was recorded as `activated by C`. The row's binding is its value."""
    *_, emission = _build([_conv(f"loglin b={b}", "inhibited")],
                          _flow("k*exp(b*subj)", "k", "b", policy="loglin"))
    assert emission.derived == derived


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


@pytest.mark.parametrize("times, refused", [((0.0, 10.0), False), ((-5.0, 10.0), True)])
def test_time_ranges_over_the_problems_experiments(times, refused):
    """review of #128 (second pass), e2e_time: `time` was never negative, though an experiment may
    start at -5. `k*C*time/(tau + time)` moves with C as `time` does: activated from 0 on, not
    shown where time can be negative."""
    rate = _rate("k*subj*time/(tau + time)", "k", "tau", stmt_type="PopulationTransition")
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
           _rate("k*(1 + g*subj)", "k", "g", stmt_type="PopulationTransition"))


def _fixed(pid: str, value: float) -> _Problem:
    return _Problem([_parameter("x0_conv_k", 1e-3, 1e3, scale="log10"),
                     _parameter(pid, value, value, estimate=0, nominal=value)])


def test_a_gate_a_condition_turns_on_is_no_refusal():
    """#138, t_gate: J's parameters were positive, and the copy of the model J is read on was
    built again evaluated, so `ko > 0` was decided. A C that `g="piecewise(0, ko > 0, 1)"` lets
    act only where a condition sets ko to 0 was refused as acting on no rate. J keeps the gate,
    and a version's conditions decide it."""
    rows = [_conv('written g="piecewise(0, ko > 0, 1)"')]
    definition = _rate("k*(1 + g*subj)", "k", "g", stmt_type="PopulationTransition")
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
                       stmt_type="PopulationTransition") | {"policy": "gated"}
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
                       stmt_type="PopulationTransition") | {"policy": "gated"}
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
    dosed = _flow("k*(1 + d*subj)", "k", "d", policy="dosed")
    rows = [_conv('dosed d="dose - 1"')]
    for default, derived in ((0.1, {"activated_by_0": "modulated_by"}), (3.0, {})):
        problem = _Problem([_parameter("x0_conv_k", 1e-3, 1e3, scale="log10")],
                           [{"conditionId": "c1", "targetId": "dose", "targetValue": 2.0}],
                           [0.0, 10.0], values={"dose": default})
        assert _signed(rows, dosed, problem)["derived"] == derived


def test_time_is_signed_over_the_problems_experiments():
    """review of #128 (second pass), e2e_time: `time` ran from 0 to the last measurement, though
    an experiment starting at -5 reads `k*C*time/(tau + time)` at negative times."""
    onset = _flow("k*subj*time/(tau + time)", "k", "tau", policy="onset")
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
    definition = _flow(rate, *names, policy="lin")
    problem = _Problem([_parameter("x0_conv_k", 1e-3, 1e3, scale="log10"), *table])
    assert _signed([_conv(f"lin{binding}")], definition, problem)["derived"] == {}


@pytest.mark.parametrize("rate", ["k*(subj - 1)", "k/(subj - 1)"])
def test_a_rate_that_can_go_negative_or_pass_a_pole_is_not_signed(rate):
    """review of #128 (second pass), sweep multi108: J rose with M2 on each side of a pole, and was
    signed so, though J(M2=0.5) = -2 and J(1.5) = +2. A J not shown never negative and finite
    claims no direction."""
    definition = _rate(rate, "k", stmt_type="PopulationTransition")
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


def test_the_warning_names_a_negative_rate_law():
    """review of #128 (second pass): it goes to the agent."""
    from petab_mcp.operations import regulator_warning

    record = _record([_conv("neg", agent="M")],
                     _flow("k*(subj - 1)", "k", policy="neg"))
    said = regulator_warning(record, None)
    assert said.startswith("`x0+conv`: its rate law can go negative, or divide by zero, for values "
                           "of its names within their ranges")
    assert "(`activated by M` reads as `modulated by M`)" in said
    assert "`k/(1 + X/K)`, not `k*(1 - X)`" in said
    assert regulator_warning(record, record) is None  # said once, for the row new or changed


_D_FORMS = ("x: D{-pS5} activates K", "y: D{pS5} inhibits K", "p: K phosphorylates S at S1")


@pytest.mark.parametrize("rows, law, how", [
    (_D_FORMS, "k*(1+subj_1/K)/(1+subj_0/K)", r"activated by D\{-pS5\}`.*never rises as D\{-pS5\} rises.*so it "
                          r"rises as the input rises \(`k\*amount\(subj_0\)/"),
    (_D_FORMS, "k*subj_0*(1+subj_1/K)", r"inhibited by D\{pS5\}`.*never falls as D\{pS5\} rises.*so it falls "
                              r"as the input rises \(`k/\(1 \+ amount\(subj_1\)/K\)`\)"),
    (("u: U is a GAP for E", "p: E{gtpbound:on} phosphorylates S at S1"), "k*enz*(1+gap_0/K)",
     r"inhibited by U`.*`k/\(1 \+ amount\(gap\)/K\)`\)"),
    # An enzyme going round the reaction drives it.
    (("a: N + S -> NS", "p: NS -> N + B"), "k/(1+obj_from_0_0/K)",
     r"activated by N`.*never rises as N rises"),
])
def test_a_reversed_chain_is_told_which_way_its_rate_must_move(rows, law, how):
    """Of two inputs of one molecule, the one reversed is named, by its form and its role."""
    from petab_mcp.operations import refuse_reversed_chains

    rows, definitions = _folded(rows, law, apart=[
        ("j: J phosphorylates D at S5", "indra_default"), ("g: G is a GEF for E", "indra_default")])
    with pytest.raises(MechanismError, match=how):
        refuse_reversed_chains(_record(rows, *definitions))


_EGF_AUTO = ("r1: EGF binds EGFR", "r2: EGFR{!EGF} autophosphorylates at Y1068")


def test_what_is_no_way_back():
    """Round forty-seven: row c needs the C row a makes, so a is no way back of b."""
    rows = "a: E -> C by K1", "b: C -> E", "c: C -> B by K1", "z: A -> P by K3"
    stmts = stmts_from_json([with_defaults(_row(row)["statement"]) for row in rows])
    net = influence.reactions(tuple(stmts))
    assert net.ways_back(net.taken([]), {len(rows) - 1}) == {1: {0}}


def test_the_least_rows_of_a_loop_turn_back():
    """Round fifty-four: two sites, each marked and cleared; no phosphatase of one turns back the
    kinase of the other."""
    rows = ("k: MEK phosphorylates ERK at T185", "p: ERK{pT185} -> ERK{-pT185}",
            "q: JAK phosphorylates ERK at Y187", "r: ERK{pY187} -> ERK{-pY187}")
    net = influence.reactions(tuple(stmts_from_json(
        [with_defaults(_row(row)["statement"]) for row in rows])))
    assert net.ways_back(net.taken([]), {0, 2}) == {1: {0}, 3: {2}}


def test_a_rate_falling_as_a_steps_enzyme_rises_is_refused():
    """K's mark no other row reads, yet the reaction makes it too."""
    from petab_mcp.operations import refuse_reversed_chains

    rows = ("k: K phosphorylates S at S1", "j: J phosphorylates S at S2")
    with pytest.raises(MechanismError, match=r"activated by K`.*never rises as K rises"):
        refuse_reversed_chains(_record([(rows, "fold")], _scheme(
            "Phosphorylation", "sub_0(mod_0='off', mod_1='off') >> sub_0(mod_0='on', mod_1='on') "
            "@ k/(1 + amount(enz_0))", "k", policy="fold")))


def test_a_row_that_binds_is_a_step_or_drives_the_reaction():
    """Driving it, EGF is its input. Another reaction is refused, naming the nearest."""
    def built(reaction: str, rate: str = "k*amount(members_0_0)") -> list:
        return _build([(_EGF_AUTO, "fold")], _scheme(
            "Autophosphorylation", f"{reaction} @ {rate}", "k", policy="fold"))

    bound = "members_0_0(egfr=1) % enz(Y1068='p', egf=1)"
    free = "members_1_0(Y1068='u', egf=None) + members_0_0(egfr=None)"
    assert _kinds(_end(built(f"{free} >> {bound}"))) == {}
    held = "members_1_0(Y1068='u') >> members_1_0(Y1068='p')"
    assert _kinds(_end(built(held))) == {"activated_by": ["EGF"]}
    with pytest.raises(MechanismError, match=r"not its rows' reactions added up: the nearest they "
                                             r"come is `EGFR\{!EGF\} -> EGFR\{pY1068, !EGF\}`"):
        built("enz(Y1068='u') >> None", "k")
    # A role is what its row writes, a bond with it.
    with pytest.raises(MechanismError, match=r"`enz` writes EGFR free of EGF, but its row writes "
                                             r"it bound to it: write the role of a row"):
        built("enz(Y1068='u', egf=None) + members_0_0(egfr=None) >> " + bound)


def _rate_of(stmt_type: str, rate: str, *parameters: str, **more) -> dict:
    return {"statement_type": stmt_type, "policy": "fold", "rate": rate,
            "parameters": list(parameters), **more}


def _folded(rows: tuple[str, ...], law: str, policy: str = "fold", apart=(), reaction=0
            ) -> tuple:
    """``rows`` joined under ``law``, a rate reading `k`, `K`, `kon` and `koff`, of the
    ``reaction``-th written for them (:func:`laws.scheme_for`), beside the rows ``apart``: what
    :func:`_build` takes."""
    last = _row(rows[-1])["statement"]
    ids = [p for p in ("k", "K", "kon", "koff") if re.search(rf"\b{p}\b", law)]
    return [(rows, policy), *apart], [_rate_of(last["type"], law, *ids, reaction=reaction)]


def _seeds(*agents: str) -> list[tuple]:
    """``agents``, each seeded at 1."""
    return [(f"s{i}", Agent._from_json(notation.parse_agent(a)), 1.0) for i, a in enumerate(agents)]


def _end(emissions):
    return next(e for e in emissions if e.joint and e.prefix == e.joint[-1])


def _kinds(emission) -> dict:
    return {k: [a["name"] for a in v] for k, v in emission.implied.items()}


_PHOS = _rate_of("Phosphorylation", "k", "k")


@pytest.mark.parametrize(
    "case",
    [
        # A step changing a molecule of the name the next row takes keeps what else it takes and
        # makes.
        (["r1: A{-pS1} + Y -> A{pS1}", "r2: A{pS1} -> B"], "A(S1='u') + Y() >> B()"),
        (["r1: F{-pS1} -> F{pS1} + D", "r2: F{pS1} is degraded"], "F(S1='u') >> D()"),
        # No enzyme is in the reaction: the rate reads it, or its constant holds it.
        (["r1: A -> S by E", "r2: S -> P by E"], "A() >> P()"),
        # A step making the molecule new, or turning it, in a state the last row keeps.
        (["r1: C -> D{pS2}", "r2: K phosphorylates D{pS2} at S1"],
         "C() >> D(S2='p', S1='p')"),
        # Round thirty-nine: a molecule the forms of which a step and the last row's way merge is
        # written in none of the states they differ in.
        (["j: S{pS5} -> P by J", "p: S -> P by K", "z: P -> Z"],
         "S() >> Z()"),
        (["r1: M{-pS5} -> M{pS5}", "r2: J phosphorylates M{pS5} at S1"],
         "M(S5='u', S1='u') >> M(S5='p', S1='p')"),
        # Round thirty. A second source of a molecule made in a state: made so.
        (["r1: T increases S{pT2}", "r2: K increases S{pT2}"],
         "None >> S(T2='p')", "k*subj_0"),
        (["r1: T increases S{activity:on}", "r2: K increases S{activity:on}"],
         "None >> S(activity='active')", "k*subj_0"),
        (["r1: T increases S{pT2}", "r2: X becomes S{pT2}"], "X() >> S(T2='p')", "k*subj"),
        # A source whose product a control row turns on before the last takes it.
        (["r1: Q becomes S", "r2: P activates S", "r3: S{activity:on} becomes L"],
         "Q() >> L()", "k*subj"),
        # A molecule made again in the state a step took it in goes round, out of the composite;
        # so does an enzyme taken and given back by two steps.
        (["r1: EI phosphorylates HPR at H15", "r2: HPR{pH15} + GLC -> C", "r3: C -> HPR + G6P"],
         "GLC() >> G6P()"),
        (["r1: S moves from cytoplasm to nucleus", "r2: S{@nucleus} -> W", "r3: W -> S + P"],
         "None >> P()"),
        (["r1: E{pS1} + S -> ES", "r2: ES -> E{pS1} + P", "r3: P -> R"], "S() >> R()"),
        (["r1: E + S -> ES", "r2: ES -> E + P", "r3: P -> Q by F"], "S() >> Q()"),
        # Round thirty-eight: a complex used up whole, a partner its row names let go, a bond
        # turned back as an enzyme is; an enzyme turned and turned back by two steps (a
        # ping-pong, a relay); two of a molecule made one and back; S bound in either state, the
        # start one going through.
        (["r1: A binds B", "r2: A{!B} -> X + B"], "A(b=None) >> X()"),
        (["r1: R binds L", "r2: R{!L} -> P"], "L(r=None) + R(l=None) >> P()"),
        (["r1: R binds L", "r2: R{!L} -> R + L + Q"], "None >> Q()"),
        (["r1: E binds S", "r2: E{!S} -> E{~S} + P"], "S(e=None) >> P()"),
        (["r1: E{-pS1} + A -> E{pS1} + P", "r2: E{pS1} + B -> E{-pS1} + Q"],
         "A() + B() >> P() + Q()"),
        (["r1: HK{-pH1} + ATP -> HK{pH1} + ADP", "r2: HK{pH1} + RR{-pD1} -> HK{-pH1} + RR{pD1}"],
         "RR(D1='u') + ATP() >> RR(D1='p') + ADP()"),
        # Round forty-five: a state made is taken unmade, whichever way the conversion is written.
        (["r1: P dephosphorylates A at S1", "r2: A -> A{pS1}"], "A(S1='u') >> A(S1='p')",
         "k/(1+enz)"),
        (["r1: P dephosphorylates A at S1", "r2: A becomes A{pS1}"], "A(S1='u') >> A(S1='p')",
         "k/(1+enz)"),
        (["r1: A + A -> B", "r2: B -> A"], "A() >> None"),
        (["r1: E + S -> ES", "r2: ES -> E + S{pS1}", "r3: S{pS1} -> P"], "S(S1='u') >> P()"),
        (["r1: ES -> E + S{pS1}", "r2: E + S -> ES", "r3: S{pS1} -> P"], "S(S1='u') >> P()"),
    ],
)
def test_a_composite_keeps_what_its_steps_take_and_make(case):
    rows, rule, law = (*case, "k")[:3]
    types = JOIN.join(_row(r)["statement"]["type"] for r in rows)
    prefixes = [_row(r)["prefix"] for r in rows]
    stmts = stmts_from_json([with_defaults(_row(r)["statement"]) for r in rows])
    library = _library([with_scheme(_rate_of(types, law, "k"), stmts)])
    parsed = bound_rows(rows, {JOIN.join(prefixes): "fold"}, library)
    model, _ = M.assemble([(s, "fold", r["prefix"], None, r["joint"])
                           for s, r in zip(stmts, parsed)], {}, library)
    assert [str(r.rule_expression) for r in model.rules] == [rule]


@pytest.mark.parametrize("rows, law, rule, kinds", [
    # Round twenty-nine: LATS1 phosphorylates the YAP1 that 14-3-3 then holds; composed into the
    # move it keeps YAP1 from, it moved YAP1{pS127}, its own inhibited form.
    (["a: LATS1 phosphorylates YAP1 at S127", "b: YWHAB binds YAP1{pS127}",
      "c: YAP1{~YWHAB} moves from cytoplasm to nucleus"], "k/(1+enz_0/K)/(1+members_0_1/K)",
     "YAP1(ywhab=None, loc='cytoplasm') >> YAP1(ywhab=None, loc='nucleus')",
     {"inhibited_by": ["LATS1", "YWHAB"]}),
    # Round thirty: the nuclear S binds J; the last row takes S where it was before its move.
    (["a: S moves from cytoplasm to nucleus", "b: S{@nucleus} binds J",
      "c: J{!S} phosphorylates S{@cytoplasm} at S1"], "k*agent_0",
     "S(loc='cytoplasm', S1='u') >> S(loc='cytoplasm', S1='p')", {}),
    # Round thirty: the last row keeps the state it asks for, which P only gives back.
    (["a: K phosphorylates S at S1", "b: P dephosphorylates S at S1", "c: S{-pS1} is degraded"],
     "k*enz_1/(1+enz_0/K)", "S(S1='u') >> None",
     {"inhibited_by": ["K"], "activated_by": ["P"]}),
])
def test_a_row_feeding_the_reaction_nothing_it_takes_is_no_step_of_it(rows, law, rule, kinds):
    _, (definition,) = _folded(tuple(rows), law)
    types = JOIN.join(_row(r)["statement"]["type"] for r in rows)
    stmts = stmts_from_json([with_defaults(_row(r)["statement"]) for r in rows])
    library = _library([
        with_scheme(definition | {"statement_type": types}, stmts)])
    parsed = bound_rows(rows, {"a+b+c": "fold"}, library)
    model, emissions = M.assemble([(s, "fold", r["prefix"], None, r["joint"])
                                   for s, r in zip(stmts, parsed)], {}, library)
    assert [str(r.rule_expression) for r in model.rules] == [rule]
    assert _kinds(_end(emissions)) == kinds


_EGF_EGFR = [{"type": "Complex", "members": [{"name": "EGF"}, {"name": "EGFR"}]},
             {"type": "Phosphorylation", "enz": {"name": "EGFR", "bound_conditions": [
                 {"agent": {"name": "EGF"}, "is_bound": True}]}, "sub": {"name": "SHC"},
              "residue": "Y", "position": "317"}]


def test_a_seed_or_a_source_of_the_ligand_a_folded_binding_reads_builds():
    """EGF seeded, or produced, is free EGF: not the complex the binding folds away."""
    _chain(_EGF_EGFR, "k*members_0_0", seeds=[("EGF", Agent("EGF"), 1.0)])
    _chain(_EGF_EGFR, "k*members_0_0", lone=({"type": "IncreaseAmount", "obj": {"name": "EGF"}},))


def test_a_seed_of_what_a_folded_row_takes_away_and_the_rate_reads_is_its_amount():
    """round thirty: M, its loss folded into the rate reading it, starts at its seed."""
    rows = [_row(r)["statement"] for r in ("d: X decreases M", "p: M phosphorylates E at S1")]
    _chain(rows, "k*enz_1/(1+subj_0)", seeds=[("M", Agent("M"), 1.0), ("X", Agent("X"), 1.0)])


def test_a_seed_of_a_catalyst_its_own_rate_reads_is_its_amount():
    """A, read by the rate, is seeded, though it starts in the form the phosphatase step folds."""
    _chain([{"type": "Dephosphorylation", "enz": {"name": "D"}, "sub": {"name": "A"},
             "residue": "S", "position": "1"},
            {"type": "Phosphorylation", "enz": Agent("A", mods=[ModCondition(
                "phosphorylation", "S", "1", False)]).to_json(), "sub": {"name": "S"},
             "residue": "S", "position": "1"}], "k*enz_0*enz_1",
           seeds=[("A", Agent("A"), 1.0),
                  ("A_pS1", Agent("A", mods=[ModCondition("phosphorylation", "S", "1")]), 1.0)])


def test_a_synthesis_from_nothing_reading_an_agent_it_does_not_name_is_told_to_name_its_subject():
    with pytest.raises(MechanismError, match=r"no subject or reactant a row could drive: give it "
                                             r"the subject that makes mRNA \(`TF increases mRNA`\)"):
        _build([("t: mRNA is produced", "written")],
               _scheme("IncreaseAmount", "None >> obj() @ k/(1+amount(Rep()))", "k"))


def test_a_step_using_up_what_the_next_row_takes_is_an_inhibitor_of_it():
    """AKT phosphorylating FOXO uses up the FOXO{-pT24} the move takes: its one path to the move
    lowers it."""
    *_, emission = _build([(("a: AKT phosphorylates FOXO at T24",
                             "m: FOXO{-pT24} moves from cytoplasm to nucleus"), "fold")],
                          _rate_of("Translocation", "k/(1+enz_0/K)", "k", "K"))
    assert _kinds(emission) == {"inhibited_by": ["AKT"]}
    assert emission.derived == {}


# ------------------------------------------------------------------- chains: fourth fuzz round


@pytest.mark.parametrize("seeds", [[], [("S", Agent("S"), 1.0)]])
def test_a_rate_reads_what_a_chain_composes_away_seeded_or_not(seeds):
    """S, made by C -> S and moved to the nucleus in one step."""
    _chain([{"type": "Conversion", "obj_from": [{"name": "C"}], "obj_to": [{"name": "S"}]},
            {"type": "Translocation", "agent": {"name": "S"}, "from_location": "cytoplasm",
             "to_location": "nucleus"}], "k*obj_to_0_0", seeds=seeds)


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


# ------------------------------------------------------------------ chains: seventh review round


def test_a_chain_through_a_mutant_composes():
    mut = [{"residue_from": "V", "position": "600", "residue_to": "E"}]
    end = _end(_chain([
        {"type": "Phosphorylation", "enz": {"name": "K"}, "sub": {"name": "A", "mutations": mut},
         "residue": "S", "position": "1"},
        {"type": "DecreaseAmount", "obj": {"name": "A", "mutations": mut, "mods": [
            {"mod_type": "phosphorylation", "residue": "S", "position": "1", "is_modified": True}]}}],
        "k*enz_0", seeds=[("A0", Agent("A", mutations=[MutCondition("600", "V", "E")]), 1.0)]))
    assert _kinds(end) == {"activated_by": ["K"]}


# ------------------------------------------------------------------- chains: eighth review round


def test_a_gate_over_a_bound_expression_keeps_both_branches():
    """A comparison over a binding's expression (`g="2*ko"`): written out by `subs`, as
    :meth:`pysb.Expression.expand_expr` does, `2*ko > 0` was decided on ko positive, and C read
    on no rate."""
    *_, emission = _build([_conv('written g="2*ko"')], _rate(
        "k*(1 + piecewise(0, g > 0, 1)*subj)", "k", "g", stmt_type="PopulationTransition"))
    assert emission.derived == {}


def test_a_chain_reaction_is_signed_again_on_a_versions_bounds():
    """What J shows of an input the reaction takes is signed again on each version's bounds:
    `k*exp(-a*S)` falls with the S inhibiting E while `a` is positive, and a bound making it
    negative is refused at the commit."""
    from petab_mcp.operations import refuse_reversed_chains

    record = _record([(("x: S inhibits E", "r: E phosphorylates S at Y1"), "fold")],
                     _rate_of("Phosphorylation", "k*exp(-a*sub)", "k", "a"))
    refuse_reversed_chains(regulation.resign(record, _Problem([_parameter("x_r_a", 1e-3, 1.0)]))[0])
    signed, failed, _ = regulation.resign(record, _Problem([_parameter("x_r_a", -1.0, -0.01)]))
    assert failed == []
    with pytest.raises(MechanismError, match=r"by row 'x', S lowers its reaction, but "
                                             r"its net rate rises as S rises"):
        refuse_reversed_chains(signed)


def test_a_chain_reaction_is_refused_on_the_versions_bounds_alone():
    """Round twenty-nine: a rate read of the A activating E, `k*A^-a`, rises with it, mass action's
    A counted, where the bounds hold `a` below one; refused while building, with every name
    positive, it could not be written. One that can go negative there is said so."""
    from petab_mcp.operations import refuse_reversed_chains, regulator_warning

    rows = [(("x: A activates E", "r: A -> B by E"), "fold")]
    record = _record(rows, _rate_of("Conversion", "k*subj_0^(-a)", "k", "a"))
    for low, high, refused in ((0.1, 0.9, False), (1.5, 2.0, True)):
        signed = regulation.resign(record, _Problem([_parameter("x_r_a", low, high)]))[0]
        assert regulator_warning(signed, None) is None
        with pytest.raises(MechanismError, match="falls as A rises") if refused else nullcontext():
            refuse_reversed_chains(signed)
    rows = [(("x: A inhibits E", "r: A -> B by E"), "fold")]
    record = _record(rows, _rate_of("Conversion", "k*(1-subj_0/K)", "k", "K"))
    signed = regulation.resign(record, _Problem([_parameter("x_r_K", 0.1, 1.0)]))[0]
    assert "its net rate can go negative, or divide by zero" in regulator_warning(
        signed, None)


def test_a_chain_on_a_seeded_complex_is_signed():
    """Round twenty-nine: with `K{!X}` seeded and no rule binding it, the binding's own model left
    the complex out, so its rules made no reaction and D was signed on nothing."""
    complex_ = Agent("K", bound_conditions=[BoundCondition(Agent("X"))])
    rows = [_row(r)["statement"] for r in ("x: D inhibits S",
                                             "p: K{!X} phosphorylates S{activity:on} at S1")]
    for rate, derived in (("k*enz/(1+subj_0)", {}),
                          ("k*enz*subj_0", {"inhibited_by_0": "activated_by"})):
        end = _end(_chain(rows, rate, seeds=[
            ("KX", complex_, 1.0), ("S", Agent("S"), 1.0), ("D", Agent("D"), 1.0)]))
        assert (_kinds(end), end.derived) == (
            {"inhibited_by": ["D"], "activated_by": ["K"]}, derived)


def test_a_chain_reaction_whose_sign_cannot_be_shown_is_said():
    from petab_mcp.operations import regulator_warning

    record = _record([(("x: S inhibits E", "r: E phosphorylates S at Y1"), "fold")],
                     _rate_of("Phosphorylation", "k*sub/(K + sub^2)", "k", "K"))
    signed, _, _ = regulation.resign(record, _Problem([_parameter("x_r_K", 1e-3, 1e3)]))
    assert "its net rate cannot be shown to move one way as S rises" in (
        regulator_warning(signed, None))


# ------------------------------------------------------------------- chains: ninth review round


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
    _build([(("r1: P dephosphorylates K at S1", "r2: K{-pS1} phosphorylates S at Y1"), "fold"),
            ("l1: A becomes K{pS1}", "mass_action"), ("l2: K becomes A", "mass_action")],
           _rate_of("Phosphorylation", "k*sub_0/(1+enz_0)", "k"))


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


def test_a_removal_of_a_form_a_folded_row_makes_is_signed_on_the_reaction_built():
    """Round nine: `X{activity:on} is degraded` after `U activates X` builds `X() >> None`, but
    its claim read the active form, which never exists, so U went unsigned: it is read as built."""
    rows = [(("x: U activates X", "r2: X{activity:on} is degraded"), "fold")]
    assert _end(_build(rows, _rate_of("DecreaseAmount", "k*subj_0/(K + subj_0)", "k", "K"))
                ).derived == {}
    assert _end(_build(rows, _rate_of("DecreaseAmount", "k/(1 + subj_0/K)", "k", "K"))
                ).derived == {"activated_by_0": "inhibited_by"}


# ------------------------------------------------------------------ chains: tenth fuzz round


def test_a_transphosphorylation_without_its_bond_is_told_to_write_it():
    from petab_mcp.statements import problems

    assert problems(notation.parse("u: U transphosphorylates at Y6")["statement"]) == [
        "a transphosphorylation phosphorylates the partner its enzyme is bound to: write the bond "
        "(`U{!U} transphosphorylates`, a dimer)"]


# ------------------------------------------------------------- chains: what the fuzz rounds found
_FOXO = [("l: AKT phosphorylates FOXO at T24", "indra_default")]


@pytest.mark.parametrize("rows, definitions, error, match", [
    # a_chain_is_refused_where_round_four_found_it_unfaithful
    *[(rows, definitions, MechanismError, match) for rows,definitions,match in [
            # A composed step's product drives no row of its own: it is formed nowhere, so the
            # row it drives leaves no trace.
            ([(("r1: G6P becomes F6P", "r2: F6P activates PFK", "r3: F6P -> FBP by PFK"), "fold")],
             [_rate_of("Conversion", "k", "k")],
             r"row 'r2' folds into its rate with nothing carrying its effect"),
        ]],
    # a_chain_is_refused_where_round_five_found_it_unfaithful
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # The last row's own catalyst, read by no row changing something else.
            ([(("c1: E phosphorylates X at S1", "c2: X{pS1} activates S",
               "c3: E phosphorylates S{activity:on} at T2"), "fold")], _PHOS,
             r"row 'c1' folds into its rate with nothing carrying "
                                r"its effect: E, an input of it, is read nowhere"),
        ]],
    # a_chain_is_refused_where_round_six_found_it_unfaithful
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # A chain ending in a row that changes nothing.
            ([(("a: R autophosphorylates at Y1", "b: R becomes R"), "fold")],
             _rate_of("PopulationTransition", "k", "k"),
             r"changes nothing its rows take"),
        ]],
    # a_chain_is_refused_where_round_seven_found_it_unfaithful
    *[(rows, [definition], ModelUpdateError, match) for rows,definition,match in [
            # A kinase beside what puts its form back: folded, nothing forms what that row takes.
            ([(("p: K phosphorylates A at S1", "c: A{pS1} becomes A{-pS1}"), "fold")],
             _rate_of("PopulationTransition", "k*enz", "k"),
             r"takes `A\{pS1\}`, which its row 'p' makes, folded away: in its scheme write"),
        ]],
    # a_chain_is_refused_where_round_eight_found_it_unfaithful
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # A removal as the last row: what it takes away is its claim.
            ([(("r1: A phosphorylates M at S1", "r2: M{pS1} decreases A"), "fold")],
             _rate_of("DecreaseAmount", "k/obj_1^2", "k"),
             r"by row 'r1', A raises its reaction, but its net rate falls "
             r"as A rises: write it to move"),
        ]],
    # A binding no later row asks for, bound or free, drives nothing: a drug binding its plain
    # target, EGF beside the receptor's dimer, L binding a kinase whatever order the rows come in.
    *[([(rows, "fold")], [_rate_of(kind, rate, *parameters)], MechanismError,
       rf"no path leads from \['{loose}'\]") for rows, kind, rate, parameters, loose in [
        (("d: TRAMETINIB binds MEK", "a: MEK phosphorylates ERK at T185"), "Phosphorylation",
         "k/(1+members_0_0/K)", ("k", "K"), "d"),
        (("b: EGF binds EGFR", "p: EGFR{!EGFR} phosphorylates SHC at Y317"), "Phosphorylation",
         "k*members_0_0", ("k",), "b"),
        (("x: X activates K", "b: K{activity:on} binds L", "k: M phosphorylates K at S1",
          "r: K{pS1} phosphorylates S at T2"), "Phosphorylation", "k*(1+subj_0)*members_1_1",
         ("k",), "b"),
        (("x: X activates K", "k: M phosphorylates K at S1", "b: K{activity:on} binds L",
          "r: K{pS1} phosphorylates S at T2"), "Phosphorylation", "k*(1+subj_0)*members_1_2",
         ("k",), "b")]],
    # round twenty-four: a turn of one activity read onto a row asking another reaches it no way.
    *[([(rows, "fold")], [_rate_of("Phosphorylation", "k*subj_0", "k")], MechanismError,
       r"no path leads from \['x'\]") for rows in [
        ("x: X activates K", "p: K{kinase:off} phosphorylates T at Y1"),
        ("x: U activates M as kinase", "r: M{transcription:off} phosphorylates A at S1")]],
    # round twenty-four: rows the chain turns into one statement are named as the agent wrote them.
    ([(("a: K activates S", "b: S{activity:on} phosphorylates T at Y2",
        "c: S phosphorylates T at Y2"), "fold")], [_rate_of("Phosphorylation", "k*subj", "k")],
     MechanismError, r"rows 'b' and 'c' are one statement once the other rows turn"),
    # round twenty-four: a row the library builds no rule for, by its own name.
    ([(("a: K phosphorylates A at S1", "b: A{pS1} moves from cytoplasm"), "fold"),
      ("c: A becomes B", "mass_action")], [_rate_of("Phosphorylation+Translocation", "k", "k")],
     MechanismError, r"row 'b', a Translocation, builds no rule under the library's own entries"),
    ([(("u: nothing -> Y by Z", "p: Y phosphorylates S at S1"), "fold")],
     [_rate_of("Phosphorylation", "k*subj_0", "k")], MechanismError,
     r"row 'u', a Conversion, builds no rule .*statement they build \(`Z increases Y`\)"),
    # round twenty-four: a catalyst written on both sides reads as one written `by` it.
    ([(("a: K phosphorylates E at S1", "b: E{pS1} + S -> E{pS1} + P"), "fold")],
     [_rate_of("Phosphorylation+Conversion", "k", "k")], MechanismError,
     r"K, an input of it, is read nowhere: read it by its role \(`enz`\)"),
    # round twenty-four: a member of a binding with no path of its own.
    ([(("b: X binds K binds Y", "p: K{~X} phosphorylates S at S1"), "fold")],
     [_rate_of("Phosphorylation", "k*members_2_0", "k")], MechanismError,
     r"X, an input of it, is read nowhere: read it by its role \(`members_0_0`\)"),
    # round twenty-five: a rate reading a form its rows fold away.
    ([(("k: K phosphorylates M{pS5} at S1", "p: M{pS1} phosphorylates E at S1"), "fold")],
     [_rate_of("Phosphorylation", "k*enz_0*sub_0", "k")], MechanismError,
     r"reads `amount\(M\(S5='p'\)\)`, but nothing .* declare it present in `seeds`"),
    # round twenty-five: a bare role two joined rows fill apart, named by position.
    ([(("r: RAF phosphorylates MEK at S218", "p: MEK{pS218} phosphorylates ERK at T185"), "fold")],
     [_rate_of("Phosphorylation", "k/(1+sub)", "k")], MechanismError,
     r"`sub` is ERK and MEK in the joined statements: write which, by its statement's position, "
     r"a list role's item first: `sub_0`, `sub_1`"),
    # round thirty-four: a list role holding several, named by item, then by row.
    *[([(("a: E + S -> ES", "d: ES -> E + P"), "fold")], [_rate_of("Conversion", rate, "k")],
       MechanismError, match) for rate, match in [
        ("k*obj_from_0", r"reads `obj_from_0`, which holds 2 agents: read each by its item, then "
                         r"its statement's position: `obj_from_0_0`, `obj_from_1_0`$"),
        ("k*obj_from", r"`obj_from` is E and ES and S in the joined statements: write which, by "
                       r"its statement's position, a list role's item first: `obj_from_0_0`, "
                       r"`obj_from_1_0`, `obj_from_1`$")]],
    # round twenty-five: two rows INDRA builds rules of one name for, each read.
    *[([(rows + ("t: X{@nucleus} increases G",), "fold")],
       [_rate_of("IncreaseAmount", "k*agent_0", "k")], MechanismError,
       rf"{form}, an input of it, is read nowhere: read it by its role \(`agent_1`\)")
      for rows, form in [(("m: X{pS1} moves from cytoplasm to nucleus",
                           "n: X{-pS1} moves from cytoplasm to nucleus"), r"X\{-pS1\}"),
                         (("n: X{-pS1} moves from cytoplasm to nucleus",
                           "m: X{pS1} moves from cytoplasm to nucleus"), r"X\{pS1\}")]],
    # round twenty-six: a feedback row acting as the form the last row's catalyst folds from.
    *[([(rows, "fold")], [_rate_of("Phosphorylation", rate, "k")], MechanismError,
       r"row 'b' folds .*: M\{pS1\}, an input of it, is read nowhere")
      for rows, rate in [
        (("a: K phosphorylates M at S1", "b: M{pS1} inhibits K", "r: M{pS1} phosphorylates E at S2"),
         "k*enz_0"),
        (("a: K{-pS9} phosphorylates M at S1", "b: M{pS1} phosphorylates K at S9",
          "r: M{pS1} phosphorylates E at S2"), "k*enz_0"),
        (("b: M{pS1} phosphorylates K at S9", "a: K{-pS9} phosphorylates M at S1",
          "r: M{pS1} phosphorylates E at S2"), "k*enz_1")]],
    # What acts stands for no row making it as it acts.
    ([(("a: K phosphorylates M at S1", "b: M{pS1} inhibits K", "r: M{pS1} phosphorylates E at S2"),
       "fold")], [_rate_of("Phosphorylation", "k*sub_0", "k")], MechanismError,
     r"row 'a' folds .*: K, an input of it, is read nowhere"),
    # round twenty-six: a complex's members alike in either order, one of them read.
    *[([(("b: A binds B binds C", "p: A{!B, !C} phosphorylates S at S1"), "fold"), (w, "indra_default")],
       [_rate_of("Phosphorylation", "k", "k")], MechanismError,
       r"B, an input of it, is read nowhere: read it by its role \(`members_1_0`\), or C by its "
       r"\(`members_2_0`\)")
      for w in ("w: B binds C", "w: C binds B")],
    # round twenty-seven: a form carried by the rows that take it, read where nothing forms it.
    ([(("k: K phosphorylates M{!X} at S1", "c: M{!X} moves from cytoplasm to nucleus",
        "p: M{pS1, @nucleus} phosphorylates A at S1"), "fold"), ("x: M binds X", "indra_default")],
     [_rate_of("Phosphorylation", "k*enz_0*agent*enz_2", "k")], MechanismError,
     r"reads `amount\(M\(S1='p', loc='nucleus'\)\)`, but nothing in the model forms it"),
    # round twenty-seven: a control row acting on the last row's product, or a step putting back
    # another's site only on the product, drives nothing.
    *[([(rows, "fold")], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)], **more)],
        MechanismError, rf"no path leads from \['{loose}'\]")
      for rows, stype, rate, more, loose in [
        (("x: X activates S{pS1}", "p: K phosphorylates S at S1"), "Phosphorylation",
         "k*enz_1*subj_0", {}, "x"),
        (("x: X activates C", "p: A -> C"), "Conversion", "k/(1+subj_0/K)", {}, "x"),
        (("x: X activates G", "s: T increases G"), "IncreaseAmount", "k/(1+subj_0/K)", {}, "x"),
        (("r0: U inhibits M", "r1: Q -> M by X"), "Conversion", "k*subj_1*subj_0",
         {}, "r0")]],
    # round twenty-eight: a move of the last row's catalyst its rate does not read; a cause a row
    # names bare, though another row names it in a form a third makes; a folded catalyst in a
    # state nothing forms; a degradation, acting only by its target's loss; a composite reading its
    # own product; a catalyst folded out unread that another binding takes.
    *[([(rows, "fold")], [_rate_of("Phosphorylation", rate, "k")], MechanismError, match)
      for rows, rate, match in [
        (("m: M moves from cytoplasm to nucleus", "r: M{@nucleus} phosphorylates E at S1"), "k",
         r"row 'm' folds into its rate with nothing carrying its effect: M, an input of "
         r"it, is read nowhere"),
        (("b: X binds K", "p: K{!X} phosphorylates M at S1", "q: K phosphorylates M at S5",
          "r: M{pS1, pS5} phosphorylates A at S2"), "k*members_0_0",
         r"row 'q' folds into its rate with nothing carrying its effect: K, an input of "
         r"it, is read nowhere"),
        (("b: S binds S", "r: K phosphorylates S{~S} at S1"), "k*members_0_0",
         r"by row 'b', S lowers its reaction, but its net rate rises as S "
         r"rises"),
    ]],
    # round twenty-nine: a folded row taking away what the reaction has or goes through, not as it
    # does.
    (*_folded(("d: S -> P by J", "p: S -> P + Q by K"), "k*(1+subj_0/subj_1)"), MechanismError,
     r"by row 'd', its rows do another way, `S -> P`: one rate is not both"),
    # round twenty-nine: an input its rows hand on, or that nothing feeds, read nowhere.
    (*_folded(("m: MDM2 moves from cytoplasm to nucleus", "n: NUTLIN binds MDM2",
     "b: MDM2{@nucleus, ~NUTLIN} binds TP53", "t: TP53{~MDM2} increases CDKN1A"),
     "k*members_0_1/(1+members_1_2/K)"), MechanismError, r"MDM2, an input of it"),
    (*_folded(("m: NFAT moves from cytoplasm to nucleus", "n: YWHA binds NFAT",
     "t: NFAT{@nucleus, ~YWHA} increases IL2"), "k/(1+members_0_1/K)"), MechanismError,
     r"NFAT, an input of it"),
    (*_folded(("a: E + S -> ES", "d: ES -> E + P", "p: P phosphorylates M at S2"), "k"),
     MechanismError, r"an input of it"),
    # round twenty-nine: a homodimer's molecule, unread or moving the rate against its binding.
    (*_folded(("b: EGFR binds EGFR", "t: EGFR{!EGFR} autophosphorylates at Y1068"), "k"),
     MechanismError, r"EGFR, an input of it"),
    (*_folded(("b: S binds S", "r: K phosphorylates S{~S} at S1"), "k*members_0_0"),
     MechanismError, r"as S rises"),
    # round twenty-nine: a subject the reaction takes in the form the chain strips.
    (*_folded(("k: K phosphorylates S at S5", "x: S{pS5} inhibits J",
     "p: J phosphorylates S at S1"), "k*sub/(1+enz_0)"), MechanismError, r"as S rises"),
    # round twenty-nine: one claim written twice.
    (*_folded(("a: A -> B", "b: A becomes B"), "k*obj_from_0"), MechanismError,
     r"are one statement"),
    # P{pS1} acts bound to the other P, which is the input: the binding turns neither's state.
    (*_folded(("b: P{pS1} binds P", "p: P{pS1, !P} phosphorylates S at S2"), "k"),
     MechanismError, r"`members_1_0`"),
    # round thirty: an input of a step, read nowhere, a control row acting on it or not.
    *[(*_folded(rows, law, policy=policy), MechanismError, match) for rows, law, policy, match in [
        (("a: E + S{-pS1} -> ES", "d: ES -> E + S{pS1}", "p: S{pS1} phosphorylates M at S2"),
         "k", "fold", "an input of it"),
        # A step's catalyst driven by what the steps make, by a row nothing reads.
        *[(rows, "k", "fold", match) for rows, match in [
            (("y: S activates E", "a: P -> S by E{activity:on}", "d: S becomes K"),
             "row 'y' .*S, an input of it, is read nowhere"),
            (("y: S phosphorylates E at S1", "a: P -> S by E{pS1}", "d: S becomes K"),
             "row 'y' .*S, an input of it, is read nowhere")]],
        # What makes the molecule already turned is a second way, from another, in any order; from
        # nothing, an input.
        *[(rows, "k", "fold", match) for a, b, c, match in [
            ("a: Y phosphorylates X at S5", "b: Z becomes X{pS5}", "c: X{pS5} becomes L",
             "by row '[ab]', its rows do another way"),
            ("a: X moves from cytoplasm to nucleus", "b: T increases X{@nucleus}",
             "c: K phosphorylates X{@nucleus} at S1", "row 'b' .*T, an input of it, is read nowhere"
             )] for rows in [(a, b, c), (b, a, c)]],
        (("x: A inhibits E", "r: A{-pS1} -> A{pS1} by E"), "k*(1+subj_0)/(1+obj_to_1)^3",
         "fold", "rises as A rises"),
    ]],
    (*_folded(("a: A -> P by J", "x: A inhibits K", "b: S -> P by K"), "k*(1+subj_0)/(1+subj_1)"),
     MechanismError, r"by row 'a', its rows do another way, `A -> P`"),
    *[(*_folded(("c: A -> S{pS1}", "p: K phosphorylates S at S1"), law, policy=policy),
       MechanismError, r"by row 'c', its rows do another way, `A -> S\{pS1\}`")
      for policy, law in [
        ("fold", "k*enz_1"), ("fold", "k*enz_1*(1+obj_from)"),
]],
    *[(*_folded((f"a: S{{{mine}}} -> P by J", f"b: S{{{own}}} -> P by K"), "k*(1+subj_0)",
                apart=[(apart, "indra_default")]), MechanismError,
      r"by row 'a', its rows do another way, `(D\{!S\}|S\{pS5\}) -> P`")
      for mine, own, apart in [("pS5", "-pS5", "f: F phosphorylates S at S5"),
                               ("!D", "~D", "f: S binds D")]],
    # Two bindings whose joined prefixes spell one name.
    ([(("a_b: D inhibits K", "c: K phosphorylates S at S1"), "fold"),
      (("a: E inhibits L", "b_c: L phosphorylates T at S1"), "fold")],
     [_rate_of("Phosphorylation", "k/(1+subj/K)", "k", "K")], MechanismError,
     r"binding 'a\+b_c' names a parameter or rule as another row or binding names its own \(a_b_c_"),
    # round thirty: what a second source makes or uses up beside the reaction.
    *[(*_folded(rows, law, policy=policy, apart=[(apart, "indra_default")]), MechanismError, match)
      for rows, law, policy, apart, match in [
        (("a: T becomes L", "c: L is produced"), "k*source_0", "fold", "q: U increases T",
         r"by row 'a', its rows do another way, `T -> L`"),
        (("x: L activates K", "p: K phosphorylates S{!L} at S1"), "k/(1+subj_0)", "fold",
         "b: L binds S", "falls as L rises"),
      ]],
    # round thirty-one: a step's molecule in both roles, a molecule made where the chain does not
    # place it, the last row's catalyst taken by its steps, a read moving against its row, and an
    # input in the reaction read so it moves nothing.
    *[(*_folded(rows, law, apart=apart), MechanismError, match)
      for rows, law, apart, match in [
        (("a: A moves from cytoplasm to nucleus",
          "b: A{@nucleus} phosphorylates A{@cytoplasm} at S1", "z: D phosphorylates A{pS1} at T2"),
         "k", [],
         r"A, an input of it, is read nowhere"),
        (("a: J increases P{@nucleus}", "z: S -> P by K"), "k*(1+subj_0)",
         [("c: P{@cytoplasm} phosphorylates Q at S1", "indra_default")],
         r"row 'z' makes P with its location unwritten, so in the cytoplasm"),
        (("x: S{pS5} inhibits K", "p: K phosphorylates S at S1"),
         "k*enz_1*(subj_0**2 - (subj_0 - 1)*(subj_0 + 1))",
         [("q: Q phosphorylates S at S5", "indra_default")],
         r"S\{pS5\} lowers its reaction, but the net rate .* does not change with it"),
      ]],
    # round thirty-one: a molecule named as a parameter its binding mints.
    (*_folded(("x: D inhibits K", "p: K phosphorylates x_p_k at S1"), "k*enz/(1+subj_0)"),
     ModelUpdateError, r"`x_p_k` names two components of the model"),
    # round thirty-two: a catalyst the composite takes or makes; a step making a catalyst others
    # give back; a fork; a substrate a folded row uses up beside a synthesis; a conversion half
    # written; steps going round a loop; what only a row folded beside forms; an input the steps
    # give back; a read of a seed the model computes.
    *[(*_folded(rows, law, policy=policy, apart=apart), MechanismError, match)
      for rows, law, policy, apart, match in [
        (("a: A -> P by J", "z: K increases P"), "k", "fold", [],
         r"by row 'a', its rows do another way, `A -> P`"),
        (("a: S{pS1} -> S{pT2}", "z: S{-pS1, pT2} -> P"), "k", "fold",
         [("q: K phosphorylates S at S1", "indra_default")],
         r"row 'a' turns `S\{pS1\}` into `S\{pT2\}`, which leaves unwritten 1 state.*"
         r"`S\{pT2, pS1\}` where they stay as they were"),
        (("a: A{pS1, @nucleus} -> A", "z: A -> P"), "k", "fold",
         [("q: K phosphorylates A at S1", "indra_default")],
         r"`A\{-pS1, @nucleus\}`, made new\)"),
        (("a: E + S -> ES", "b: ES -> E + B", "x: E inhibits K", "p: K phosphorylates B at S2"),
         "k*enz_3", "fold", [], r"row 'x' .*: E, an input of it, is read nowhere"),
        (("a: A -> B by U", "b: T increases B"), "k*(1+subj_0)*(1+obj_from_0)", "fold", [],
         r"by row 'a', its rows do another way, `A -> B`"),
        (("a: S -> P{@nucleus} by K", "t: P moves to nucleus"), "k", "fold", [],
         r"by row 'a', its rows do another way, `S -> P\{@nucleus\}`"),
      ]],
    (*_folded(("a: K phosphorylates S at S1", "p: P dephosphorylates S at S1"), "k*enz_0*enz_1"),
     ModelUpdateError, r"takes `S\{pS1\}`, which its row 'a' makes, folded away: in its scheme "
     r"write what that row takes, `sub\(S1='u'\)`"),
    # round thirty-three: a partner left unwritten; a control row folded beside what it turns
    # back; a binding making a carried catalyst; loops off the steps with a row of no subject; a
    # fork's advice; a molecule taken twice; a catalyst in another form; one molecule as catalyst
    # and reactant; a step's substrate and a composite ending in a degradation read against their
    # rows.
    *[(*_folded(rows, law, policy=policy, apart=apart), error, match)
      for rows, law, policy, apart, error, match in [
        (("a: X -> S", "z: S{~B} -> S{pT2}"), "k", "fold", [], MechanismError,
         r"`S\{~B\}` into `S\{pT2\}`, which leaves unwritten 1 state\(s\) or partner\(s\)"),
        (("a: X -> S", "z: S{!B} -> S{pT2}"), "k", "fold", [("q: S binds B", "indra_default")],
         MechanismError, r"\(`S\{pT2, !B\}` where they stay as they were\)"),
        (("s: SOS is a GEF for KRAS", "n: NF1 is a GAP for KRAS"), "k*gef", "fold", [],
         ModelUpdateError, r"takes `KRAS\{gtpbound:on\}`, which its row 's' makes, folded away"),
        (("x: CAMP activates PKA", "i: PKI inhibits PKA"), "k*subj_0", "fold", [],
         ModelUpdateError, r"takes `PKA\{activity:on\}`, which its row 'x' makes, folded away"),
        (("c: S -> M by E{pS1}", "x: M + E{-pS1} -> ME"), "k*subj_0", "fold", [], MechanismError,
         r"its rate reads `amount\(E\(S1='p'\)\)`, but nothing in the model forms it"),
      ]],
    # A form the scheme takes that nothing forms, or that its own rows fold away.
    *[(*_folded(rows, law), ModelUpdateError, match) for rows, law, match in [
        (("a: D binds D", "z: D{!D} -> D + D"), "k*(1+members)",
         r"takes `D\{!D\}`, which its row 'a' makes, folded away"),
        (("a: A -> B", "p: S{pS5} + S + B -> D"), "k",
         r"takes `S\{pS5\}`, which nothing forms: seed it"),
        (("b: S{pT5} -> S{pS1, -pT5} by K", "c: L phosphorylates S{pS1} at T5"), "k*subj",
         r"takes `S\{pT5, -pS1\}`, which nothing forms: seed it, or in its scheme"),
        (("a: PP2A dephosphorylates NFAT at S1", "b: CN dephosphorylates NFAT{-pS1} at S5"),
         "k*enz_0", r"takes `NFAT\{pS1, pS5\}`, which nothing forms: seed it\."),
        (("b: L dephosphorylates A{pT5} at S1", "c: A{-pS1, pT5} -> W"), "k*enz",
         r"takes `A\{pT5, pS1\}`, which nothing forms: seed it"),
      ]],
    # round thirty-five: ways back by state, advice from the rows.
    *[(*_folded(rows, law), MechanismError, match) for rows, law, match in [
        (("c: S{pS1} -> S{-pS1} + Y by E", "y: Y activates K", "p: K phosphorylates S at S1"),
         "k*subj_0", r"row 'y' .*: Y, an input of it, is read nowhere: read it by its role"),
        (("y: S binds E", "a: P -> S by E{!S}", "d: S becomes K"), "k",
         r"E, an input of it, is read nowhere"),
        # A catalyst made new by its own row.
        (("b: X -> Y + E by E{pS1}", "z: Y -> P"), "k*(1+subj_0)",
         r"its rate reads `amount\(E\(S1='p'\)\)`, but nothing in the model forms it"),
        # An input made by the way back of a step, or by a row in another form.
        (("m: M moves from cytoplasm to nucleus", "y: Q -> M{@nucleus} by P",
          "z: M{@nucleus} increases G"), "k*subj_1",
         r"row 'm' .*: M, an input of it, is read nowhere: read it by its role \(`agent`\)"),
        (("x: D inhibits K", "p: A + B -> C by K"), "k*obj_from_0",
         r"binding 'x\+p'.*which row 'x' leaves empty.*`obj_from_0_1`, `obj_from_1_1`"),
        (("c: S -> SP by K", "r: SP -> S by E", "d: SP -> Q by E"), "k*subj_0",
         r"row 'r' .*: E, an input of it, is read nowhere: read it by its role \(`subj_1`\)"),
      ]],
    # round thirty-eight: a way through changing nothing beside one that does (an unspelt row
    # taking back what the reaction makes; one turning the start form); a trimer; a row making
    # what the reaction makes, beside it, with no subject; a row taking the reaction's product;
    # a last row turning nothing its rows give it; a row making in one form what the last takes
    # in another; rows taking a molecule in a state and in none.
    *[(*_folded(rows, law), MechanismError, match) for rows, law, match in [
        (("b: A binds B binds C", "p: K phosphorylates A{!B, !C} at S1"), "k",
         r"B, an input of it, is read nowhere: .*\(`members_1_0`\), or C by its"),
        (("j: P is produced", "p: S -> P by K"), "k",
         r"row 'j' folds into its rate .*: it acts by nothing a rate reads: bind it apart"),
        (("a: DHAP -> G3P by TPI", "z: F16BP -> DHAP + G3P by ALDO"), "k",
         r"by row 'a', its rows do another way, `DHAP -> G3P`"),
        (("k: K phosphorylates R at Y1", "c: R{pY1} -> R{pY1, @endosome} by DNM"), "k*enz_0",
         r"writes loc of R on one side only"),
        (("g: OAA + GLU -> ASP + AKG by GOT2",
          "t: ASP{@mitochondria} -> ASP{@cytoplasm} by SLC25A12"), "k",
         r"by row 'g', its rows do another way, `OAA \+ GLU -> ASP\{@cytoplasm\} \+ AKG`"),
    ]],
    # round thirty-eight: a scheme writing what no row writes; one reading listed once.
    *[([(rows, "fold")], [_scheme(stype, scheme, "k", policy="fold")], MechanismError, match)
      for rows, stype, scheme, match in [
        (("a: K phosphorylates S at S1", "z: J phosphorylates S{pS1} at S2"), "Phosphorylation",
         "sub_1(mod_0='on', mod_1='off') >> sub_1(mod_0='on', mod_1='on') @ k*amount(enz_0)",
         r"takes `S\{pS1\}`, which row 'a' makes: write that row a step of it"),
        (("b: Y binds S", "c: X activates S{!Y}", "p: S{activity:on} -> P"), "Conversion",
         "subj() >> obj_to() @ k", r"the nearest they come is `S\{activity:on\} -> P`$")]],
    # round thirty-eight, after: a move leaving unwritten where it makes its product.
    (*_folded(("x: INS activates GLUT1", "t: GLC{@extracellular} -> GLC by GLUT1{activity:on}"),
              "k*subj_0"), MechanismError,
     r"turns `GLC\{@extracellular\}` into `GLC`, leaving unwritten where it makes it"),
    # round thirty-nine: a dimer's dissociation feeding
    # its binding; a way going round beside one changing nothing; a move changing nothing; an
    # unspelt row's two ways, a phosphotransfer and a co-substrate going round; two activity
    # types; a location made in one form and taken in another; two products told apart in any
    # order; a step's bound product a row apart reads; a second source read by nothing; a loop
    # off the ways; two forms of one molecule taken at once; an enzyme given back changed.
    *[(*_folded(rows, law, apart=apart), MechanismError, match)
      for rows, law, apart, match in [
        (("a: A{pS1} -> C + B", "b: C -> C{pS1} + A", "z: C + A -> C{pS1}"), "k", [],
         r"takes `[AC]`, which row '[ab]' makes"),
        (("a: S -> S{@nucleus}", "z: S{@nucleus} -> P"), "k", [],
         r"no path leads from \['a'\]"),
        (("p: S + ATP -> S{pS1} + ADP by K", "d: S{pS1} is degraded"), "k*subj_0", [],
         r"takes `S\{pS1\}`, which row 'p' makes: write that row a step of it"),
        (("a: K{kinase:off} -> K{kinase:on} by X", "d: K{activity:on} is degraded"), "k*subj_0",
         [], r"no path leads from \['a'\]"),
        (("g: OAA + GLU -> ASP + AKG by GOT2",
          "t: ASP{@mitochondria} -> ASP{@cytoplasm} by SLC25A12",
          "a: ASP{@cytoplasm} -> ASN by ASNS"), "k", [],
         r"by row 'g', its rows do another way, `OAA \+ GLU -> ASN \+ AKG`"),
        (("j: GLC + ATP -> G6P + ADP", "p: GLC -> G6P by HK2"), "k*subj", [],
         r"ATP, an input of it, is read nowhere.* \(`obj_from_1_0`\)"),
        # One way back for every reader: a row whose product another row reads drives on (A
        # of `A becomes B` before `B phosphorylates M`; RR of the relay), and a way back taking
        # only what the last row makes leaves what it would form formed by nothing.
        (("a: A becomes B", "b: B becomes A", "p: B phosphorylates M at S2"), "k", [],
         r"row 'a' folds .* A, an input of it, is read nowhere"),
        (("a: HK{-pH1} + ATP -> HK{pH1} + ADP", "b: HK{pH1} + RR{-pD1} -> HK{-pH1} + RR{pD1}",
          "p: RR{pD1} phosphorylates S at S1"), "k", [],
         r"HK\{-pH1\}, an input of it, is read nowhere: .*, or ATP by its"),
        # round forty: a way back feeds nothing, so what the row it turns back converts on is
        # its input still.
        (("m: Y -> K", "n: K -> Y by E", "p: K phosphorylates S at S2"), "k/(1+subj_1)", [],
         r"Y, an input of it"),
        (("m: K{-pS1} -> K{pS1}", "n: PP dephosphorylates K at S1",
          "p: K{pS1} phosphorylates S at S2"), "k/(1+enz_1)", [], r"K\{-pS1\}, an input of it"),
        (("b: X binds K", "u: K{!X} -> K{~X} + X{~K}", "p: K{~X} phosphorylates S at S1"), "k", [],
         r"row 'b' .*: X, an input of it"),
        (("a: E binds S", "d: E{!S} -> E{~S} + S{~E}", "p: E{~S} phosphorylates M at S1"), "k",
         [], r"row 'a' .*: S, an input of it"),
        # A drain of what a step makes, spelt by its state or not, asks for what drives it.
        *(((f"a: {step}", f"b: {s} -> E", f"c: {s} -> C + A"), "k", [],
           r"row 'b' folds into its rate .*: B, an input of it")
          for step, s in (("Z -> S by B", "S"), ("S{-pS1} -> S{pS1} by B", "S{pS1}"))),
        # An input no path leads on from does not stand for one it does.
        (("a: C -> A", "b: K dephosphorylates C at S1", "c: P phosphorylates C at S1"), "k*sub",
         [], r"row 'b' .*: K, an input of it, is read nowhere"),
        (("a: C + D -> A", "b: K dephosphorylates D at S1", "c: K phosphorylates D at S1"),
         "k*sub_1", [], r"row 'a' .*: C, an input of it, is read nowhere"),
        (("a: B -> A by A", "b: A{pS1} -> D by K"), "k*subj_1", [],
         r"no path leads from \['a'\]"),
        # Rows feeding only each other.
        (("a: K -> B", "b: B -> E + K{pS1}", "c: E phosphorylates A at S1"), "k", [],
         r"row 'a' folds into its rate .*: K, an input of it, is read nowhere"),
      ]],
])
def test_a_chain_is_refused_where_a_fuzz_round_found_it_unfaithful(rows, definitions, error, match):
    with pytest.raises(error, match=match):
        _build(rows, *definitions)


@pytest.mark.parametrize("amount", ["x_p_rate", "x_p_rate*2", "x_p_inhibited_by_0"])
def test_a_seed_reading_a_rate_is_refused(amount):
    """Round thirty-two: libSBML's circular dependency, the seed reading the rate over its own
    species; round thirty-three: one reading an amount the rate reads became a fitted constant."""
    rows, definitions = _folded(("x: D inhibits K", "p: K phosphorylates S at S1"),
                                "k*enz/(1+subj_0)")
    read = amount.split("*")[0]
    with pytest.raises(ModelUpdateError, match=rf"seed 'S' starts at .* reads `{read}`"):
        _build(rows, *definitions, seeds=[("S", Agent("S"), amount)])


def test_a_seed_of_a_complex_may_take_a_members_name():
    """Round thirty-three: seed 'X' of K{!X} was refused for an `X_init` clash, though X, which it
    declares, gets no seed of its own."""
    seed = Agent("K", bound_conditions=[BoundCondition(Agent("X"))])
    _build([("b: X binds K", "indra_default"), ("p: K phosphorylates S at S1", "indra_default")],
           seeds=[("X", seed, 1.0)])


def test_a_row_minting_a_molecules_seed_is_told_to_rename_the_row():
    """Round thirty-three: it was told to rename the molecule, which named nothing twice."""
    definition = {"statement_type": "Phosphorylation", "policy": "w", "parameters": ["init"],
                  "scheme": "enz() + sub(mod='off') >> enz() + sub(mod='on') @ init"}
    with pytest.raises(ModelUpdateError, match=r"`S_init`, the seed the server gives molecule S, "
                                               r"is a constant .* rename the row or its parameter"):
        _build([("S: K phosphorylates S at S1", "w")], definition)


@pytest.mark.parametrize("row", ["a: A{pS1} becomes A{pT2}", "a: A{pS1} -> A{pT2}"])
def test_a_row_turning_a_molecule_into_itself_half_written_is_refused(row):
    """Round thirty-two: alone, the rule making A{pT2} new without S1 failed in BioNetGen."""
    with pytest.raises(MechanismError, match=r"row 'a' turns `A\{pS1\}` into `A\{pT2\}`"):
        _built([("q: K phosphorylates A at S1", "indra_default"), (row, "mass_action")])


@pytest.mark.parametrize("row, rule", [
    ("d: A{!B} -> A + B", "A(b=1) % B(a=1) >> A(b=None) + B(a=None)"),
    ("d: A{!B} -> X + B", "A(b=1) % B(a=1) >> X() + B(a=None)"),
])
def test_a_conversion_making_a_partner_it_takes_lets_go_of_it(row, rule):
    """Round thirty-three: B, carried out of the complex with its bond unwritten, failed in
    BioNetGen as a molecule made new without its site."""
    from petab_mcp import notation

    rows = ["b: A binds B", row]
    stmts = stmts_from_json([with_defaults(notation.parse(r)["statement"]) for r in rows])
    model, (_, emission) = M.assemble(
        [(stmts[0], "indra_default", "b"), (stmts[1], "mass_action", "d")], {}, dict(M.REGISTRY))
    assert [str(model.rules[r].rule_expression) for r in emission.rules] == [rule]
    _built([("b: A binds B", "indra_default"), (row, "mass_action")])


def test_a_conversion_letting_go_of_a_partner_takes_no_product_away():
    """Round thirty-four: A and B, its products, matched inside the complex it takes, so its own
    reaction was named a step taking the product away."""
    end = _end(_build([(("a: K phosphorylates E at S1", "z: A{!B} -> A + B by E{pS1}"), "fold"),
                       ("q: A binds B", "indra_default")],
                      _rate_of("Phosphorylation+Conversion", "k*enz_0", "k")))
    assert "consumes" not in end.rate and _kinds(end) == {"activated_by": ["K"]}


def test_a_seed_places_no_molecule_a_row_makes():
    """Round thirty-two: a seed of P in the endosome, where no row places it, moved where z makes
    P, so nothing formed the P{@nucleus} q reads."""
    _built([("z: S -> P by K", "indra_default"),
            ("q: P{@nucleus} phosphorylates Q at S1", "indra_default")],
           seeds=[("P_endosome", Agent("P", location="endosome"), 1.0)])


def test_a_molecule_named_as_a_late_seed_is_refused():
    """Round thirty-two: B, made by one way of a `|` line, is seeded after the first check, and
    PySB's duplicate `B_init` escaped as a failed expansion."""
    iso = {"statement_type": "Conversion", "policy": "iso",
           "scheme": "obj_from() | obj_to() @ kon, koff", "parameters": ["kon", "koff"]}
    with pytest.raises(ModelUpdateError, match=r"`B_init` names two components .*`<molecule>_init`"):
        _build([("c: A -> B", "iso"), ("q: K phosphorylates B_init at S1", "indra_default")], iso)


def test_a_seed_named_as_a_parameter_a_row_mints_is_refused():
    """Round thirty-three: seed `x_p` starts at `x_p_init`, the `init` binding x+p mints, and PySB's
    duplicate escaped `make_changes`."""
    with pytest.raises(ModelUpdateError, match=r"seed 'x_p' starts at `x_p_init`, which a row "):
        _build([(("x: D inhibits K", "p: K phosphorylates S at S1"), "fold")],
               _rate_of("Phosphorylation", "init/(1+subj_0)", "init"),
               seeds=[("x_p", Agent("S"), 1.0)])


def test_a_seed_named_as_a_molecule_is_refused_as_that():
    """Round thirty-four: seed `B` beside molecule `B_init` was told a row mints `B_init`."""
    with pytest.raises(ModelUpdateError, match=r"seed 'B' starts at `B_init`, the name of a "
                                               r"molecule a row names: name the seed apart"):
        _build([("q: K phosphorylates B_init at S1", "indra_default")],
               seeds=[("B", Agent("B"), 1.0)])


@pytest.mark.parametrize("rows, law, seed, implied", [
    # Round thirty-three: PTEN's conversion back beside PI3K's, as its phosphatase is; a mutant
    # taken and given back by the steps, made new as it was.
    (("q: PIP3 -> PIP2 by PTEN", "p: PIP2 -> PIP3 by PI3K"), "k/(1+subj_0/K)", "PIP2",
     {"inhibited_by": ["PTEN"]}),
    (("a: R{mut:V600E} -> RI", "b: RI -> R + L"), "k", "R{mut:V600E}", {}),
    # A seed elsewhere places nothing: P starts in the nucleus the rows name, not the endosome
    # first by name.
    (("a: J increases P{@nucleus}", "z: S -> P by K"), "k*(1+subj_0)", "P{@endosome}",
     {"activated_by": ["J"]}),
    # Round thirty-four: a row putting back what the last row makes keeps the state the last row
    # takes, so the rule runs on the seeded A{pS1}.
    (("k: K phosphorylates A at S1", "t: A{pS1} becomes A{-pS1}"), "k*enz_0", "A{pS1}",
     {"inhibited_by": ["K"]}),
    (("k: K phosphorylates A at S1", "t: A{pS1} -> A{-pS1} by E"), "k*subj_1/(1+enz_0)", "A{pS1}",
     {"inhibited_by": ["K"], "activated_by": ["E"]}),
])
def test_a_chain_on_a_seeded_molecule_builds(rows, law, seed, implied):
    """It records the inputs ``implied``, with ``seed`` declared, and its rules react."""
    written, definitions = _folded(rows, law)
    emissions = _build(written, *definitions,
                       seeds=[("s", Agent._from_json(notation.parse_agent(seed)), 1.0)])
    assert _kinds(_end(emissions)) == implied
    assert "none" not in _end(emissions).rate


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
             _rate_of("Autophosphorylation", "k*members_0_0", "k",
                      reaction=1), {"activated_by": ["EGF"]}, {}),
            ([(("r1: EGF binds EGFR", "r2: EGFR{!EGF} autophosphorylates at Y1068"), "fold")],
             _rate_of("Autophosphorylation", "k", "k"), {}, {}),
            # A conversion using up the next row's catalyst lowers it.
            ([(("r1: E -> F by K", "r2: E phosphorylates A at S1"), "fold")],
             _rate_of("Phosphorylation", "k/(1+subj)", "k"), {"inhibited_by": ["K"]}, {}),
        ]],
    # a_chain_builds_and_signs_where_round_four_found_it_wrong
    *[(rows, [definition], {"implied": implied, "derived": derived}) for rows,definition,implied,derived in [
            # A phosphatase undoing what the kinase makes lowers it.
            ([(("r: RAF phosphorylates MEK at S218", "d: PP2A dephosphorylates MEK at S218",
                "p: MEK{pS218} phosphorylates ERK at T185"), "fold")],
             _rate_of("Phosphorylation", "k*enz_0/(1 + enz_1)", "k"),
             {"activated_by": ["RAF"], "inhibited_by": ["PP2A"]}, {}),
            # A control row feeds no phosphatase it does not turn: C stays an inhibitor, reversed.
            ([(("x: C inhibits E", "k: K phosphorylates E at S5", "d: P dephosphorylates E at S5",
                "p: E{pS5} phosphorylates S at S1"), "fold")],
             _rate_of("Phosphorylation", "k*subj_0*enz_1/(1 + enz_2/K)", "k", "K"),
             {"inhibited_by": ["C", "P"], "activated_by": ["K"]}, {"inhibited_by_0": "activated_by"}),
            # A step feeding a control row that ends the chain composes into its activation.
            ([(("p: CDK7 phosphorylates CDK1 at T161", "a: CycB activates CDK1{pT161}"), "fold")],
             _rate_of("Activation", "k*enz_0", "k"), {"activated_by": ["CDK7"]}, {}),
            # A binding of the last row's own enzyme, the receptor named first.
            ([(("r1: EGFR binds EGF", "r2: EGFR{!EGF} autophosphorylates at Y1068"), "fold")],
             _rate_of("Autophosphorylation", "k*members_1_0", "k"), {"activated_by": ["EGF"]}, {}),
        ]],
    # a_chain_builds_and_signs_where_round_five_found_it_wrong
    *[(rows, [definition], {"implied": implied, "derived": derived}) for rows,definition,implied,derived in [
            # A GAP starves RAF's binding of RAS, the RAS it binds read.
            ([(("r0: NF1 is a GAP for RAS", "r1: RAS{gtpbound:on} binds RAF",
                "r2: RAF{!RAS} phosphorylates MEK at S218"), "fold"),
              ("r3: SOS is a GEF for RAS", "indra_default")],
             _rate_of("Phosphorylation", "k*ras/(1+gap_0/K)", "k", "K"),
             {"inhibited_by": ["NF1"], "activated_by": ["RAS"]}, {}),
            # The trace carried through a move and a binding of what moved.
            ([(("r0: K phosphorylates A at S1", "r1: A{pS1} moves from cytoplasm to nucleus",
                "r2: A{pS1, @nucleus} binds B", "r3: B{!A} phosphorylates S at T1"), "fold")],
             _rate_of("Phosphorylation", "k*enz_0", "k"), {"activated_by": ["K"]}, {}),
            # A phosphatase before its kinase lowers it, as after it.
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
             _rate_of("PopulationTransition", "k", "k"), {}, {}),
            # A control row before a composed step drives the composite.
            ([(("x: D0 inhibits A", "y: A{activity:on} becomes B", "z: B becomes C"), "fold")],
             _rate_of("PopulationTransition", "k/(1+subj_0)", "k"),
             {"inhibited_by": ["D0"]}, {}),
        ]],
    # a_chain_builds_where_round_six_found_it_refused
    *[(rows, [definition], {"implied": implied}) for rows,definition,implied in [
            # Two kinases of one site each raise it.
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
              ("l: X binds S", "indra_default")], _rate_of("DecreaseAmount", "k*enz", "k"),
             {"activated_by": ["K"]}),
            # A substrate activating its kinase, then phosphorylated and degraded.
            ([(("x: ERK activates RSK", "y: RSK phosphorylates ERK at S1", "z: ERK{pS1} is degraded"),
               "fold")], _rate_of("DecreaseAmount", "k*subj_0*enz", "k"),
             {"activated_by": ["RSK"]}),
        ]],
    # a_chain_builds_where_round_seven_refused_it
    *[([rows, *_FOXO] if "FOXO" in str(rows) else [rows], [definition], {"implied": kinds}) for rows,definition,kinds in [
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
        ]],
    # a_chain_is_read_as_round_thirteen_found_it_should_be
    *[(rows, [definition], {"derived": derived, "ways": ways}) for rows,definition,derived,ways in [
            # Cetuximab blocking EGF's activation of EGFR: an input of that activation.
            ([(("x: CETUXIMAB inhibits EGFR", "a: EGF activates EGFR"), "fold")],
             _rate_of("Activation", "k*subj_1/(1+subj_0/K)", "k", "K"), {}, {}),
            ([(("x: CETUXIMAB inhibits EGFR", "a: EGF activates EGFR"), "fold")],
             _rate_of("Activation", "k*subj_1*subj_0", "k"), {"inhibited_by_0": "activated_by"}, {}),
        ]],
    # round fourteen
    *[(rows, [definition], {"implied": implied, "derived": derived, "ways": ways})
      for rows, definition, implied, derived, ways in [
            # A GEF before a GAP undoes the GAP's turn: it lowers it.
            ([(("x: SOS1 is a GEF for KRAS", "g: NF1 is a GAP for KRAS"), "fold"),
              ("z: SOS2 is a GEF for KRAS", "indra_default")], _rate_of("Gap", "k*gap_1*gef_0", "k"),
             {"inhibited_by": ["SOS1"], "activated_by": ["NF1"]},
             {"inhibited_by_0": "activated_by"}, {}),
        ]],
    # round fifteen
    *[(rows, [definition], {"implied": implied, "derived": derived, "ways": ways})
      for rows, definition, implied, derived, ways in [
            # A control row on what the reaction takes, beside a state it turns on another agent:
            # signed by its own sign, not an input of that turn.
            ([(("x: X inhibits A",
                "r: A{activity:on} + B{activity:off} -> B{activity:on}"), "fold"),
              ("z: B{activity:on} becomes B{activity:off}", "mass_action")],
             _rate_of("Conversion", "k*subj_0", "k"),
             {"inhibited_by": ["X"]}, {"inhibited_by_0": "activated_by"}, {}),
            # An input of a conversion turning the state keeps that turn.
            ([(("x: X inhibits EGFR", "a: EGFR{activity:off} becomes EGFR{activity:on}"), "fold")],
             _rate_of("PopulationTransition", "k/(1+subj_0)", "k"),
             {"inhibited_by": ["X"]}, {}, {}),
        ]],
    # round sixteen
    *[(rows, [definition], {"implied": implied, "derived": derived})
      for rows, definition, implied, derived in [
            # A link driving no way is no way of its row: EGF drives SHC's phosphorylation through
            # the receptor's autophosphorylation, though that row writes EGFR unbound to EGF.
            ([(("b: EGF binds EGFR", "t: EGFR{!EGF} autophosphorylates at Y1068",
                "p: EGFR{pY1068} phosphorylates SHC at Y317"), "fold")],
             _rate_of("Phosphorylation", "k*members_0_0/(K+members_0_0)", "k", "K"),
             {"activated_by": ["EGF"]}, {}),
            # Putting back the K{activity:on} the row spends drives it.
            ([(("x: X activates K", "r: K{activity:on} + C{activity:off} -> K{activity:off} + "
                "C{activity:on}"), "fold"), ("z: L activates K", "indra_default")],
             _rate_of("Conversion", "k*(1+subj_0)", "k"),
             {"activated_by": ["X"]}, {}),
        ]],
    # round twenty-one: a phosphatase undoing a removal chain's step lowers it.
    ([(("k: K phosphorylates S at S1", "p: P dephosphorylates S at S1", "d: S{pS1} is degraded"),
       "fold")], [_rate_of("DecreaseAmount", "k*enz_0/(1+enz_1)", "k")],
     {"implied": {"activated_by": ["K"], "inhibited_by": ["P"]}}),
    # round twenty-two: a phosphatase undoing the last row is no product feedback on a rate.
    ([(("d: DUSP6 dephosphorylates ERK at T185", "m: MEK phosphorylates ERK at T185"), "fold")],
     [_rate_of("Phosphorylation", "k*enz_1/(1+enz_0/K)", "k", "K")],
     {"implied": {"inhibited_by": ["DUSP6"], "activated_by": ["MEK"]}}),
    # round twenty-two: a folded row undoing another folds nothing away: USP7 read on MDM2's
    # step beside P53's synthesis.
    ([(("u: MDM2 ubiquitinates P53 at K48", "b: USP7 deubiquitinates P53 at K48",
        "d: P53{ubK48} is degraded"), "fold"), ("l: P53 is produced", "indra_default")],
     [_rate_of("DecreaseAmount", "k*enz_0/(1+enz_1)", "k")],
     {"implied": {"activated_by": ["MDM2"], "inhibited_by": ["USP7"]}}),
    # round seventeen: a catalyst turns nothing: X acts on C's turn alone.
    ([(("x: X inhibits C", "r: C{activity:off} -> C{activity:on} by K{activity:on}"), "fold"),
      ("z: L activates K", "indra_default")],
     [_rate_of("Conversion", "k*subj_1/(1+subj_0)", "k")],
     {"implied": {"inhibited_by": ["X"], "activated_by": ["K"]}, "derived": {}}),
    # A bridge between two others: X makes the K{!X, ~Y} p acts by, Y takes it but makes q's.
    ([(("b: X binds K binds Y", "q: K{!X, !Y} phosphorylates S at S1",
        "p: K{!X, ~Y} phosphorylates S{pS1} at S2"), "fold")],
     [_rate_of("Phosphorylation", "k*members_0_0*members_2_0", "k")],
     {"implied": {"activated_by": ["X"], "modulated_by": ["Y"]},
      "derived": {"modulated_by_0": "activated_by"}}),
    # round twenty-four: a dimer of liganded receptors, expanded with two of the receptor.
    *[(rows, [definition], {"implied": implied}) for rows, definition, implied in [
        ([(("l: EGF binds EGFR", "t: EGFR{!EGF, !EGFR} autophosphorylates at Y1068"), "fold"),
          ("d: EGFR binds EGFR", "indra_default")],
         _rate_of("Autophosphorylation", "k*members_0_0", "k"), {"activated_by": ["EGF"]}),
        ([(("b: EGF binds EGFR", "d: EGFR{!EGF} binds EGFR{!EGF}",
            "p: EGFR{!EGFR} phosphorylates SHC at Y317"), "fold")],
         _rate_of("Phosphorylation", "k*members_0_0", "k"), {"activated_by": ["EGF"]}),
        ([(("j: JAK phosphorylates STAT at Y701", "d: STAT{pY701} binds STAT{pY701}",
            "t: STAT{!STAT} increases IRF1"), "fold")],
         _rate_of("IncreaseAmount", "k*enz_0", "k"), {"activated_by": ["JAK"]}),
        # A folded four-member binding, each partner read.
        ([(("b: A binds B binds C binds D", "p: A{!B, !C, !D} phosphorylates S at S1"), "fold")],
         _rate_of("Phosphorylation", "k*members_1_0*members_2_0*members_3_0", "k"),
         {"activated_by": ["B", "C", "D"]}),
        # A molecule bound to two.
        ([(("x: D inhibits K", "p: K{!X, !Y} phosphorylates S at S1"), "fold"),
          ("bx: K binds X", "indra_default"), ("by: K binds Y", "indra_default")],
         _rate_of("Phosphorylation", "k*enz_1/(1+subj_0/K)", "k", "K"),
         {"inhibited_by": ["D"], "activated_by": ["K"]}),
        # A step read by what it takes, under a target written with two sites.
        ([(("c: A{-pS1} -> A{pS1}", "k: K phosphorylates A at S2",
            "p: A{pS1, pS2} phosphorylates T at Y1"), "fold")],
         _rate_of("Conversion+Phosphorylation+Phosphorylation", "k*obj_from_0_0*enz_1", "k"),
         {"activated_by": ["A", "K"]}),
        # A binding cascade: no path through a binding and its own undoing.
        ([(("a: EGF binds EGFR", "b: GRB2 binds EGFR{!EGF}",
            "p: GRB2{!EGFR} phosphorylates S at S1"), "fold")],
         _rate_of("Phosphorylation", "k*members_0_0", "k"), {"activated_by": ["EGF"]}),
        # A row taking what another turns it to reads that row's product: m moves FOXO{-pT24}.
        ([(("a: AKT phosphorylates FOXO at T24", "m: FOXO{-pT24} moves from cytoplasm to nucleus",
            "t: FOXO{@nucleus} increases G"), "fold")],
         _rate_of("IncreaseAmount", "k*agent_1/(1+enz_0/K)", "k", "K"),
         {"inhibited_by": ["AKT"], "activated_by": ["FOXO"]}),
        # A binding holding back what the last row takes.
        ([(("b: IKB binds NFKB", "m: NFKB{~IKB} moves from cytoplasm to nucleus"), "fold")],
         _rate_of("Translocation", "k/(1+members_0_0)", "k"), {"inhibited_by": ["IKB"]}),
        # A control row reads alike before or after the step on its object.
        *[([(rows, "fold")], _rate_of("Phosphorylation", rate, "k"),
            {"inhibited_by": ["D"], "activated_by": ["RAF"]}) for rows, rate in [
            (("x: D inhibits RAF", "k: RAF phosphorylates MEK at S218",
              "p: MEK{pS218} phosphorylates ERK at T185"), "k*enz_1/(1+subj_0)"),
            (("k: RAF phosphorylates MEK at S218", "x: D inhibits RAF",
              "p: MEK{pS218} phosphorylates ERK at T185"), "k*enz_0/(1+subj_1)")]],
    ]],
    # round twenty-four: a phosphatase beside its kinase lowers it; a site turned both ways read
    # modified.
    *[([(rows, "fold"), *apart], [_rate_of("Phosphorylation", rate, "k")],
       {"implied": implied, "derived": derived}) for rows, apart, rate, implied, derived in [
        (("r: RAF phosphorylates MEK at S218", "d: PP2A dephosphorylates MEK at S218",
          "p: MEK{pS218} phosphorylates ERK at T185"), [("y: MEK{-pS218} binds KSR", "indra_default")],
         "k*enz_0*sub_0/(1 + enz_1)", {"activated_by": ["RAF", "MEK"], "inhibited_by": ["PP2A"]},
         {}),
        (("a: K phosphorylates S at S1", "b: K{-pT5} dephosphorylates S at S1",
          "c: S{pS1} phosphorylates T at T1"), [], "k*enz_0/(1+enz_1)",
         {"modulated_by": ["K", "K"]},
         {"modulated_by_0": "activated_by", "modulated_by_1": "activated_by"}),
        (("p: P dephosphorylates M at S1", "k: K phosphorylates M at S1",
          "r: M{pS1} phosphorylates A at S2"), [], "k*enz_1*enz_0",
         {"inhibited_by": ["P"], "activated_by": ["K"]}, {"inhibited_by_0": "activated_by"}),
    ]],
    # round twenty-five: written in another order, as in the first: a cascade, a feedback loop, a
    # move a binding holds back, a binding of what a step takes free; a homodimer keeps both its
    # receptors, so EGF only raises the rate.
    *[([(rows, "fold")], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)])],
       {"implied": implied}) for rows, stype, rate, implied in [
        (("m: MEK{pS218} phosphorylates ERK at T185", "x: SORAFENIB inhibits RAF",
          "r: RAF phosphorylates MEK at S218", "p: ERK{pT185} phosphorylates ELK1 at S383"),
         "Phosphorylation", "k*enz_2/(1+subj_1)",
         {"inhibited_by": ["SORAFENIB"], "activated_by": ["RAF"]}),
        (("y: RSK phosphorylates ERK at S1", "x: ERK activates RSK", "z: ERK{pS1} is degraded"),
         "DecreaseAmount", "k*subj_1*enz", {"activated_by": ["RSK"]}),
        (("m: FOXO{-pT24} moves from cytoplasm to nucleus", "a: AKT phosphorylates FOXO at T24",
          "t: FOXO{@nucleus} increases G"), "IncreaseAmount", "k*agent_0/(1+enz_1/K)",
         {"inhibited_by": ["AKT"], "activated_by": ["FOXO"]}),
        *[(rows + ("t: K phosphorylates NFKB{@nucleus} at S1",), "Phosphorylation",
           f"k*enz_2/(1+members_0_{rows.index('b: IKB binds NFKB')})",
           {"inhibited_by": ["IKB"], "activated_by": ["K"]})
          for rows in [("b: IKB binds NFKB", "m: NFKB{~IKB} moves from cytoplasm to nucleus"),
                       ("m: NFKB{~IKB} moves from cytoplasm to nucleus", "b: IKB binds NFKB")]],
        (("k: K phosphorylates Y{~X} at S5", "x: X binds Y", "p: Y{pS5} phosphorylates T at S1"),
         "Phosphorylation", "k*enz_0/(1+members_0_1)", {"inhibited_by": ["X"], "activated_by": ["K"]}),
        *[(rows + ("t: NFKB{@nucleus} increases NFKBIA",), "IncreaseAmount", rate,
           {"activated_by": up, "inhibited_by": ["IKB"]}) for rows, rate, up in [
            (("i: IKK phosphorylates IKB at S32", "b: IKB{-pS32} binds NFKB",
              "m: NFKB{~IKB} moves from cytoplasm to nucleus"), "k*enz_0*agent_2/(1+members_0_1)",
             ["IKK", "NFKB"]),
            (("m: NFKB{~IKB} moves from cytoplasm to nucleus", "b: IKB{-pS32} binds NFKB",
              "i: IKK phosphorylates IKB at S32"), "k*enz_2*agent_0/(1+members_0_1)",
             ["NFKB", "IKK"])]],
        (("l: EGF binds EGFR", "d: EGFR{!EGF} binds EGFR{!EGF}",
          "t: EGFR{!EGFR} autophosphorylates at Y1068", "z: EGFR{pY1068} phosphorylates SHC at Y317"),
         "Phosphorylation", "k*members_0_0", {"activated_by": ["EGF"]}),
    ]],
    # round twenty-six: in either order alike; a conversion strips what it makes as a
    # phosphorylation does; a kinase feeding its phosphatase lowers nothing; an inhibitor's object
    # form and an activator's kept.
    *[([(rows, "fold"), *apart], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)])],
       {"implied": implied}) for rows, apart, stype, rate, implied in [
        *[(pre + (last,), [], stype, rate.format(**{r[0]: i for i, r in enumerate(pre)}), implied)
          for pre0, last, stype, rate, implied in [
              (("c: A -> M", "k: K phosphorylates M at S1"), "d: M{pS1} is degraded",
               "DecreaseAmount", "k*enz_{k}", {"activated_by": ["K"]}),
              (("s: A -> B", "u: K phosphorylates B at S1"), "d: B{pS1} -> C", "Conversion",
               "k*enz_{u}", {"activated_by": ["K"]}),
              (("k: SRC phosphorylates FAK at Y397", "b: SRC binds FAK{pY397}"),
               "p: FAK{!SRC} phosphorylates PXN at Y118", "Phosphorylation", "k*enz_{k}",
               {"activated_by": ["SRC"]}),
              (("t: EGFR autophosphorylates at Y1068", "g: GRB2 binds EGFR{pY1068}"),
               "p: GRB2{!EGFR} phosphorylates S at S1", "Phosphorylation", "k*enz_{t}",
               {"activated_by": ["EGFR"]})]
          for pre in (pre0, pre0[::-1])],
        # A path steps on only into a reaction taking what the one before changed: T's new M is
        # not the M{pS1} degraded.
        (("t: T increases M", "d: M is degraded", "k: K phosphorylates M at S1",
          "z: M{pS1} phosphorylates S at S2"), [], "Phosphorylation", "k*subj_0*enz_2",
         {"activated_by": ["T", "K"]}),
        (("j: J phosphorylates M at S5", "k: K phosphorylates M at S1",
          "p: P dephosphorylates M at S1", "r: M{pS1, pS5} phosphorylates E at S2"), [],
         "Phosphorylation", "k*enz_0*enz_1/(1+enz_2)",
         {"activated_by": ["J", "K"], "inhibited_by": ["P"]}),
        (("x: TRAMETINIB inhibits MEK{pS218}", "p: MEK{pS218} phosphorylates ERK at T185"),
         [("r: RAF phosphorylates MEK at S218", "indra_default")], "Phosphorylation",
         "k*enz_1/(1+subj_0/K)", {"inhibited_by": ["TRAMETINIB"], "activated_by": ["MEK"]}),
        (("x: X activates K{pS5}", "r: K{activity:on} phosphorylates S at S1"),
         [("l: L phosphorylates K at S5", "indra_default")], "Phosphorylation", "k*subj_0*obj",
         {"activated_by": ["X", "K"]}),
    ]],
    # round twenty-seven: a molecule made new where a row states it, a catalyst made new in a
    # state, 14-3-3 holding YAP1{pS127} away from the YAP1 asked free of it.
    *[([(rows, "fold")], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)], **more)],
       {"implied": implied}) for rows, stype, rate, more, implied in [
        *[(rows, "IncreaseAmount", rate, {}, {"activated_by": ["TF"]}) for rows, rate in [
            (("t: TF increases MRNA{@nucleus}", "e: MRNA{@nucleus} moves from nucleus to cytoplasm",
              "l: MRNA{@cytoplasm} increases PROT"), "k*subj_0"),
            (("e: MRNA{@nucleus} moves from nucleus to cytoplasm", "t: TF increases MRNA{@nucleus}",
              "l: MRNA{@cytoplasm} increases PROT"), "k*subj_1")]],
        (("c: PROCASP3 -> CASP3{activity:on} by CASP8", "p: PARP -> CPARP by CASP3{activity:on}"),
         "Conversion", "k*subj_0", {}, {"activated_by": ["CASP8"]}),
        # A folded catalyst read as its making rows take it, as read in turn: primed, moved.
        (("a: A phosphorylates M{@cytoplasm} at S5", "v: M{pS5} moves from cytoplasm to nucleus",
          "k: K phosphorylates M{pS5, @nucleus} at S1", "p: M{pS1} phosphorylates E at S1"),
         "Phosphorylation", "k*enz_0*enz_2", {}, {"activated_by": ["A", "K"]}),
        (("a: LATS1 phosphorylates YAP1 at S127", "y: YWHAB binds YAP1{pS127}",
          "m: YAP1{~YWHAB} moves from cytoplasm to nucleus"), "Translocation",
         "k/(1+enz_0/K)/(1+members_0_1/K)", {}, {"inhibited_by": ["LATS1", "YWHAB"]}),
    ]],
    # rounds twenty-six and twenty-seven: a second source of the last row's product raises it.
    *[([(rows, "fold"), *apart], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)])],
       {"implied": implied}) for rows, apart, stype, rate, implied in [
        *[((row, "p: K phosphorylates S at S1"), [], "Phosphorylation", f"k*enz_1*{role}",
           {"activated_by": [row[3], "K"]}) for row, role in (
               ("c: U increases S{pS1}", "subj"), ("j: J phosphorylates S at S1", "enz_0"))],
        (("x: X inhibits EGFR", "a: EGF inhibits EGFR"), [("l: L activates EGFR", "indra_default")],
         "Inhibition", "k*subj_1*(1+subj_0/K)", {"activated_by": ["X", "EGF"]}),
        (("y: Y activates S", "x: X activates S"), [], "Activation", "k*subj_1*subj_0",
         {"activated_by": ["Y", "X"]}),
        (("h: H is a GEF for RAS", "s: SOS is a GEF for RAS"), [], "Gef", "k*gef_1*gef_0",
         {"activated_by": ["H", "SOS"]}),
    ]],
    # round twenty-eight: a second producer, a degrader competing with a conversion, a phosphatase
    # of the last row's site, a drug holding the target the next row asks free of it, a folded
    # catalyst in the state it starts in, and a row driving the last both ways, directly and by a
    # path.
    *[([(rows, "fold")], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)])],
       {"implied": implied, "derived": derived})
      for rows, stype, rate, implied, derived in [
        (("c: CTNNB1 increases MYC", "u: STAT3 increases MYC"), "IncreaseAmount", "k*subj_0",
         {"activated_by": ["CTNNB1"]}, {}),
        (("d: D decreases A", "c: A -> K", "r: K phosphorylates E at S1"), "Phosphorylation",
         "k*obj_from_1/(1+subj_0)", {"inhibited_by": ["D"], "activated_by": ["A"]}, {}),
        (("d: PP2A dephosphorylates ERK at T185", "a: SRC phosphorylates ERK at Y187",
          "m: MEK phosphorylates ERK{pY187} at T185"), "Phosphorylation", "k*enz_1/(1+enz_0/K)",
         {"inhibited_by": ["PP2A"], "activated_by": ["SRC"]}, {}),
        (("s: SORAFENIB binds RAF", "r: RAF{~SORAFENIB} phosphorylates MEK at S218",
          "p: MEK{pS218} phosphorylates ERK at T185"), "Phosphorylation",
         "k*enz_1/(1+members_0_0/K)", {"inhibited_by": ["SORAFENIB"], "activated_by": ["RAF"]}, {}),
        (("b: P16 binds CDK4", "c: CYCD + CDK4{~P16} -> CYCDCDK4",
          "p: CYCDCDK4 phosphorylates RB at S780"), "Phosphorylation",
         "k*obj_from_0_1*obj_from_1_1/(1+members_0_0/K)",
         {"inhibited_by": ["P16"], "activated_by": ["CYCD", "CDK4"]}, {}),
        (("k: K phosphorylates X at S5", "q: X{pS5, @nucleus} phosphorylates M at S1",
          "p: M{pS1} phosphorylates A at S1"), "Phosphorylation", "k*enz_0",
         {"activated_by": ["K"]}, {}),
    ]],
    # A homodimer holding S from the kinase that takes it alone: S, its only cause, lowers the rate.
    ([(("b: S binds S", "r: K phosphorylates S{~S} at S1"), "fold")],
     [_rate_of("Phosphorylation", "k/(1+members_0_0/K)", "k", "K")], {"derived": {}}),
    # round twenty-nine: second sources, and a loss of what the reaction does not have.
    (*_folded(("a: GLC + ATP -> G6P + ADP by HK1", "b: GLC -> G6P by HK2"), "k*(subj_0+subj_1)"),
     {"implied": {"activated_by": ["HK1", "HK2"]}}),
    (*_folded(("a: GLC -> G6P by HK1", "b: GLC -> G6P by HK2"), "k*(subj_0+subj_1)"),
     {"implied": {"activated_by": ["HK1", "HK2"]}}),
    (*_folded(("a: T decreases M", "b: U decreases M"), "k*(subj_0+subj_1)"),
     {"implied": {"activated_by": ["T", "U"]}}),
    (*_folded(("i: IKK phosphorylates IKB at S32", "d: IKB{pS32} is degraded", "b: IKB binds NFKB",
     "m: NFKB{~IKB} moves from cytoplasm to nucleus"), "k*enz_0/(1+members_0_2)"),
     {"implied": {"activated_by": ["IKK"], "inhibited_by": ["IKB"]}}),
    # round twenty-nine: an input handed on by a row acting as a form of it, a location written
    # with a space.
    (*_folded(("x: CYC binds CDK", "j: CAK phosphorylates CDK{!CYC} at T160",
     "p: CDK{pT160} phosphorylates RB at S780"), "k*members_0_0*enz_1"),
     {"implied": {"activated_by": ["CYC", "CAK"]}}),
    (*_folded(("s: GRB2 binds SOS", "m: SOS{!GRB2} moves from cytoplasm to membrane",
     "g: SOS{@membrane} is a GEF for RAS"), "k*members_0_0"),
     {"implied": {"activated_by": ["GRB2"]}}),
    (*_folded(("a: EGF binds EGFR", "c: SRC phosphorylates EGFR{!EGF} at Y1068",
     "d: EGFR{pY1068} phosphorylates M at S1"), "k*members_0_0*enz_1"),
     {"implied": {"activated_by": ["EGF", "SRC"]}}),
    (*_folded(("k: K phosphorylates STAT at Y1", "m: STAT{pY1} moves from cytoplasm to nucleus",
     "b: STAT{@nucleus} binds P300", "p: P300{!STAT} phosphorylates H3 at S1"), "k*enz_0"),
     {"implied": {"activated_by": ["K"]}}),
    (*_folded(("m: MDM2 moves from cytoplasm to nucleus", "n: NUTLIN binds MDM2",
     "b: MDM2{@nucleus, ~NUTLIN} binds TP53", "t: TP53{~MDM2} increases CDKN1A"),
     "k*members_0_1/(1+agent_0/K)"), {"implied": {"inhibited_by": ["MDM2"],
     "activated_by": ["NUTLIN"]}}),
    (*_folded(("b: IKB binds NFKB", "k: IKK decreases IKB{~NFKB}",
     "m: NFKB{~IKB} moves from cytoplasm to nucleus"), "k*(1+subj_1)/(1+members_0_0)"),
     {"implied": {"activated_by": ["IKK"], "inhibited_by": ["IKB"]}}),
    (*_folded(('a: RAS{@"plasma membrane"} phosphorylates RAF at S1',
     "p: RAF{pS1} phosphorylates MEK at S1"), "k*enz_0"), {"implied": {"activated_by": ["RAS"]}}),
    (*_folded(("b: S binds S", "r: K phosphorylates S{~S} at S1"), "k/(1+members_0_0/K)"),
     {"implied": {}}),
    # round twenty-nine: an input driving both ways; an active form made new.
    (*_folded(("b: D phosphorylates S at S1", "a: D binds K", "p: K{~D} phosphorylates S at S1"),
     "k*enz_0"), {"implied": {"activated_by": ["D"]}}),
    (*_folded(("c: PROCASP3 -> CASP3 by CASP8", "x: XIAP inhibits CASP3",
     "z: PARP -> CPARP by CASP3"), "k*subj_0/(1+subj_1/K)"),
     {"implied": {"activated_by": ["CASP8"], "inhibited_by": ["XIAP"]}}),
    # round twenty-nine: a read of the last row's own product; a complex given back changed; steps
    # in any order.
    (*_folded(("a: A -> B", "c: B -> C"), "k/(1+obj_to_0_1/K)"), {}),
    (*_folded(("a: E + S{-pS1} -> ES", "d: ES -> E + S{pS1}"), "k"), {}),
    (*_folded(("a: A becomes S", "b: L phosphorylates S at S5",
               "c: S{pS5} is phosphorylated at T2"),
     "k"), {}),
    # round twenty-nine: what the rows feed on, what a binding acts on and a catalyst folded away
    # are no inputs to be read, but signed where a rate reads them.
    (*_folded(("a: A + Y -> B by U", "p: B phosphorylates S at S1"),
     "k*subj_0*obj_from_0_0/(1+obj_from_1_0)"),
     {"implied": {"activated_by": ["U", "A", "Y"]}, "derived": {"activated_by_2": "inhibited_by"}}),
    (*_folded(("b: D binds RAF", "p: RAF{~D} phosphorylates S at S1"),
     "k/(1+members_1_0)/(1+members_0_0)"), {"implied": {"inhibited_by": ["D"],
     "activated_by": ["RAF"]}, "derived": {"activated_by_0": "inhibited_by"}}),
    # An input of three rows driving the reaction both ways (S, by its claims) is signed by none.
    *[(*_folded(("x: S inhibits K", "y: S activates J", "z: J activates K",
                 "p: K phosphorylates S at S1"), law),
       {"implied": {"activated_by": ["J"]}, "derived": {}})
      for law in ("k*(1+sub)*(1+obj_1)", "k/(1+sub)*(1+obj_1)")],
    # X reaches the last row through a phosphatase, by the phosphatase's direct effect.
    (*_folded(("x: X activates P", "d: P dephosphorylates S at S1", "p: K phosphorylates S at S1"),
     "k/(1+subj_0*enz_1)"), {"implied": {"inhibited_by": ["X", "P"]}, "derived": {}}),
    # Two steps as near the last row compose in the order they feed, whichever is joined first.
    (*_folded(("b: L phosphorylates S at S5", "a: A becomes S",
               "c: S{pS5} is phosphorylated at T2"),
     "k*enz"), {"implied": {"activated_by": ["L"]}, "derived": {}}),
    # What a binding acts on, in the reaction: its own read claims nothing.
    (*_folded(("b: IKB binds NFKB", "m: NFKB{~IKB} moves from cytoplasm to nucleus"),
     "k*(1+members_1_0/K)/(1+members_0_0/K)"), {"implied": {"inhibited_by": ["IKB"]},
     "derived": {}, "ways": {}}),
    # round thirty: a phosphatase beside its kinase before the unphosphorylated form.
    *[(*_folded(rows, law), {"implied": {"inhibited_by": ["LATS1"], "activated_by": ["PP1"]},
                             "derived": {}})
      for g, p, m in [("g: LATS1 phosphorylates YAP1 at S127", "p: PP1 dephosphorylates YAP1 at S127",
                       "m: YAP1{-pS127} moves from cytoplasm to nucleus")]
      for rows, law in [((g, p, m), "k*enz_1/(1+enz_0/K)"), ((p, g, m), "k*enz_0/(1+enz_1/K)")]],
    # round thirty: AKT keeps FOXO out of the nucleus a row later too.
    (*_folded(("a: AKT phosphorylates FOXO at T24", "b: YWHA binds FOXO{pT24}",
               "m: FOXO{~YWHA} moves from cytoplasm to nucleus", "t: FOXO{@nucleus} increases BIM"),
              "k*agent/(1+enz_0/K)/(1+members_0_1/K)"),
     {"implied": {"inhibited_by": ["AKT", "YWHA"], "activated_by": ["FOXO"]}, "derived": {}}),
    # round thirty: an enzyme taken and given back over two steps, read.
    (*_folded(("a: E + S -> ES", "d: ES -> E + P", "p: P phosphorylates M at S2"),
              "k*obj_from_0_0*obj_from_1_0"), {"implied": {"activated_by": ["E", "S"]}}),
    (*_folded(("a: E + S{-pS1} -> ES", "d: ES -> E + S{pS1}", "p: S{pS1} phosphorylates M at S2"),
              "k*obj_from_0_0*obj_from_1_0"), {"implied": {"activated_by": ["E", "S"]}}),
    # round thirty: an intermediate steps up, or the catalyst under a folded row's role, signed as
    # its rows are.
    *[(*_folded(rows, law, policy=policy), {"implied": implied, "derived": derived})
      for rows, law, policy, implied, derived in [
        *[(("m: M phosphorylates K at S9", "p: K{-pS9} phosphorylates S at S1"), law, "fold",
           {"inhibited_by": ["M"], "activated_by": ["K"]}, derived) for law, derived in [
               ("k/(1+enz_0)/(1+sub_0)", {"activated_by_0": "inhibited_by"}),
               ("k/(1+enz_0)/(1+enz_1)", {"activated_by_0": "inhibited_by"}),
               ("k/(1+enz_0)*(1+sub_0)", {})]],
        # An input that feeds a conversion too, by both its rows; two inputs a bond tells apart.
        (("x: A activates K", "a: A -> B by U", "i: B inhibits K", "p: K phosphorylates S at S1"),
         "k/(1+subj_1/K)/(1+subj_0)", "fold", {"modulated_by": ["A"], "inhibited_by": ["U"]},
         {"modulated_by_0": "inhibited_by"})]],
    # round thirty: inputs the reaction takes, bound in it or sharing a form, each read as its own.
    *[(*_folded(rows, law, apart=[(apart, "indra_default")]), {"derived": {}, "ways": ways})
      for rows, law, apart, ways in [
        (("x: L inhibits K", "p: K phosphorylates S{!L} at S1"), "k/(1+subj_0)", "b: L binds S",
         {"L": -1}),
        (("x: S{pS5} inhibits K", "y: S activates K", "p: K phosphorylates S at S1"),
         "k*subj_1/(1+subj_0/K)", "j: J phosphorylates S at S5", {"S{pS5}": -1, "S": 1}),
        (("y: S activates K", "x: S{pS5} inhibits K", "p: K phosphorylates S at S1"),
         "k*subj_0/(1+subj_1/K)", "j: J phosphorylates S at S5", {"S{pS5}": -1, "S": 1}),
        (("x: S{!D} inhibits K", "y: D activates K", "p: K phosphorylates S{!D} at S1"),
         "k*subj_1/(1+subj_0/K)", "b: D binds S", {"S{!D}": -1, "D": 1})]],
    (*_folded(("x: S activates K", "p: S{-pS1} -> S{pS1} by K"), "k*(1+subj_0/K)/(1+obj_to/K)^2"),
     {"ways": {"S": 1}}),
    # round thirty: M, whose loss is folded away, read, may be lost by another row too.
    (*_folded(("d: X decreases M", "p: M phosphorylates E at S1"), "k*enz_1/(1+subj_0)",
              apart=[("u: U decreases M", "indra_default")]),
     {"implied": {"inhibited_by": ["X"], "activated_by": ["M"]}, "derived": {}}),
    # round thirty: the catalyst a folded row uses up, read in the form the last row writes.
    (*_folded(("a: K -> R by J", "z: K{~D} phosphorylates S at S1"),
              "k/(1+obj_from_0)/(1+subj_0)", apart=[("y: D binds K", "indra_default")]),
     {"implied": {"inhibited_by": ["J"], "activated_by": ["K"]},
      "derived": {"activated_by_0": "inhibited_by"}}),
    # round thirty: a second source from the reaction's substrate, in a form of it, with another
    # beside it, or making the product from nothing.
    *[(*_folded((a, b), "k*(1+subj_0)", apart=[("f: F phosphorylates S at S5", "indra_default")]),
       {"implied": {"activated_by": ["J"]}, "derived": {}}) for a, b in [
        ("a: S{pS5} -> P by J", "b: S -> P by K"), ("a: S -> P by J", "b: S{pS5} -> P by K"),
        ("a: S + A -> P by J", "b: S -> P by K"), ("a: S -> P + X by J", "b: S -> P by K"),
        ("a: J increases P", "b: S -> P by K")]],
    # round thirty: K, read only, by the row it makes the reaction in.
    *[(*_folded(("a: K -> R by J", "r: R inhibits S", "z: K phosphorylates S{activity:on} at S1"),
                law, policy=policy),
       {"implied": {"inhibited_by": ["J"], "activated_by": ["K"]}, "derived": {}})
      for policy, law in [
        ("fold", "k*enz/(1+subj_0)"),
]],
    # round thirty: a rate that can go negative, or pass a pole, has no direction for S either.
    *[(*_folded(("x: S activates K", "p: K phosphorylates S at S1"), law), {"ways": {"S": None}})
      for law in ("k*(K-subj_0)", "k/(K-subj_0)")],
    # round thirty-one: an autophosphorylation docked on, a row fed with no subject, a binding's
    # target, a catalyst binding its substrate and a co-product, each signed by its rows; an input
    # of a step mass action carries, its read unclaimed.
    (*_folded(("i: IKBA binds NFKB", "k: IKK phosphorylates IKBA{!NFKB} at S32",
               "d: IKBA{pS32} is degraded", "m: NFKB{~IKBA} moves from cytoplasm to nucleus"),
              "k*enz_1/(1+members_0_0/K)"),
     {"implied": {"inhibited_by": ["IKBA"], "activated_by": ["IKK"]}, "derived": {}}),
    *[(*_folded(rows, law, policy=policy), {"implied": implied, "derived": {}, "ways": ways})
      for rows, law, policy, implied, ways in [
        (("a: EGF binds EGFR", "t: EGFR{!EGF} autophosphorylates at Y1068",
          "g: GRB2 binds EGFR{pY1068}", "r: GRB2{!EGFR} phosphorylates SOS at S1"),
         "k*members_0_0", "fold", {"activated_by": ["EGF"]}, {}),
        (("a: AGT -> ANG1 by REN", "b: ANG1 -> ANG2", "x: ANG2 activates AGTR1",
          "p: AGTR1 phosphorylates JAK2 at Y1007"), "k*enz*subj_0", "fold",
         {"activated_by": ["REN", "AGTR1"]}, {}),
        (("a: A1 -> B1", "x: B1 activates E", "p: B1 -> C1 by E"), "k*(1+obj_from_0_0/K)", "fold",
         {}, {}),
        (("a: E + S -> ES", "b: ES -> E + P", "z: P -> Q by F"), "k", "fold", {}, {}),
      ]],
    # round thirty-two: a step's substrate saturating, and a composite's catalyst, which mass
    # action carries; a molecule made new beside its taken form; a move with no `from`; an
    # autophosphorylation folded.
    *[(*_folded(rows, law, policy=policy, apart=apart), expect)
      for rows, law, policy, apart, expect in [
        (("a: A1 -> B1", "p: B1 -> C1 by E"), "k*subj_1/(1+obj_from_0_0/K)", "fold", [],
         {"ways": {}}),
        (("a: E + S -> ES", "p: ES -> E + B"), "k", "fold", [], {"ways": {}}),
        (("a: A{pS1} -> B", "z: B -> A"), "k", "fold",
         [("q: K phosphorylates A at S1", "indra_default")], {"implied": {}}),
        (("t: TF increases P", "m: P moves to nucleus", "r: P{@nucleus} increases G"), "k*subj_0",
         "fold", [], {"implied": {"activated_by": ["TF"]}}),
        (("t: R autophosphorylates at Y1", "p: R{pY1} phosphorylates S at S1"), "k*enz_0", "fold",
         [], {"implied": {"activated_by": ["R"]}}),
      ]],
    # round thirty-one: a substrate read beside the input among its forms, not signed, so said.
    (*_folded(("x: S{pS5} inhibits K", "p: K phosphorylates S at S1"),
              "k*enz_1*sub_1/(1 + subj_0/K)",
              apart=[("q: Q phosphorylates S at S5", "indra_default")]),
     {"ways": {"S{pS5}": None}}),
    # round thirty-three: opposing conversions feeding a control row; Michaelis-Menten rows and a
    # ping-pong enzyme feeding one, their enzyme read; an enzyme taken free of an inhibitor; a
    # molecule starting where a move takes it from; a molecule made new beside two of its forms;
    # a step's substrate read both ways, claiming nothing.
    *[(*_folded(rows, law, apart=apart), expect) for rows, law, apart, expect in [
        (("p: PIP2 -> PIP3 by PI3K", "q: PIP3 -> PIP2 by PTEN", "x: PIP3 activates PDK1",
          "a: PDK1 phosphorylates AKT at T308"), "k*subj_0/(1+subj_1/K)", [],
         {"implied": {"activated_by": ["PI3K"], "inhibited_by": ["PTEN"]}}),
        (("a: E + S -> ES", "d: ES -> E + P", "x: P activates K", "u: K phosphorylates M at S1"),
         "k*obj_from_0_0*obj_from_1_0", [], {"implied": {"activated_by": ["E", "S"]}}),
        (("a: E + S1 -> EP + P1", "b: EP + S2 -> E + P2", "u: P2 increases Q"),
         "k*obj_from_0_0*obj_from_1_0*obj_from_1_1", [],
         {"implied": {"activated_by": ["E", "S1", "S2"]}}),
        (("i: I binds E", "a: E{~I} + S -> ES", "d: ES -> E + P"), "k/(1+members_0_0/K)", [],
         {"implied": {"inhibited_by": ["I"]}}),
        (("c: PRE -> G by E", "m: G moves from plasma_membrane to endosome",
          "p: G{@endosome} phosphorylates S at S1"), "k*subj_0*obj_from_0_0", [],
         {"implied": {"activated_by": ["E", "PRE"]}}),
        (("a: A{pS1} + A{pT2} -> B", "z: B -> A"), "k",
         [("q: K phosphorylates A at S1", "indra_default"),
          ("r: L phosphorylates A at T2", "indra_default")], {"implied": {}}),
        (("a: S -> I by E", "p: I -> B by K"), "k*subj_0/(1+obj_from_0_0)**3", [],
         {"ways": {}}),
      ]],
    # round thirty-four: a step feeding one of two forms of a name the last row takes, by state
    # or by location.
    *[(*_folded(rows, "k", apart=apart), {"implied": {}})
      for rows, apart in [
        (("a: X -> A{pS1}", "z: A{pS1} + A{-pS1, pT2} -> C"),
         [("r: L phosphorylates A at T2", "indra_default")]),
        (("a: X -> A{@nucleus}", "z: A{@nucleus} + A{@cytoplasm} -> C"), []),
      ]],
    # round thirty-four: the folded catalyst read stands for the form its row takes, its start
    # state written or not.
    *[(*_folded(rows, f"k*{role}"), {"implied": {"activated_by": [name]}})
      for rows, role, name in [
        (("m: TF{@cytoplasm} moves from cytoplasm to nucleus", "t: TF{@nucleus} increases M"),
         "agent", "TF"),
        (("d: TF{-pS1} is phosphorylated at S1", "t: TF{pS1} increases M"), "sub", "TF"),
        (("m: NFKB{~IKB} moves from cytoplasm to nucleus", "t: NFKB{@nucleus} increases M"),
         "agent", "NFKB"),
      ]],
    # round thirty-four: a way back, spelt as its row writes it or not, signed down beside a step
    # or the last row; uncatalysed, beside a catalysed one.
    *[(*_folded(rows, law), {"implied": implied}) for rows, law, implied in [
        (("p: PIP2 -> PIP3 by PI3K", "q: PIP3 -> PIP2 by PTEN", "x: PIP3 activates PDK1",
          "a: PDK1 phosphorylates AKT at T308"), "k*subj_0*obj_from_0_0/(1+subj_1/K)",
         {"activated_by": ["PI3K", "PIP2"], "inhibited_by": ["PTEN"]}),
        (("c: S -> SP by K", "r: SP -> S by PP", "d: SP is degraded"), "k*subj_0/(1+subj_1/K)",
         {"activated_by": ["K"], "inhibited_by": ["PP"]}),
        (("c: PIP2 -> PIP3 by PI3K", "r: PIP3 -> PIP2 by PTEN", "d: PIP3 -> PI34P2 by SHIP2"),
         "k*subj_0/(1+subj_1/K)", {"activated_by": ["PI3K"], "inhibited_by": ["PTEN"]}),
        (("c: G6P -> F6P by GPI", "q: F16BP -> F6P by FBP1", "p: F6P -> F16BP by PFK"),
         "k*subj_0/(1+subj_1/K)", {"activated_by": ["GPI"], "inhibited_by": ["FBP1"]}),
        (("a: A -> Y by E", "b: Y -> A by F", "c: A becomes B"), "k*subj_1/(1+subj_0)",
         {"inhibited_by": ["E"], "activated_by": ["F"]}),
        (("s: RASGDP -> RASGTP by SOS", "h: RASGTP -> RASGDP", "x: RASGTP activates RAF",
          "m: RAF phosphorylates MEK at S218"), "k*subj_0", {"activated_by": ["SOS"]}),
        (("k: K phosphorylates S at S1", "h: S is dephosphorylated at S1",
          "x: S{pS1} activates T", "p: T phosphorylates U at S2"), "k*enz_0",
         {"activated_by": ["K"]}),
        (("y: A{!B} -> A + B by P", "z: A{~B} + B -> A{!B} by K"), "k/(1+subj_0)",
         {"inhibited_by": ["P"]}),
        (("y: PIP3 -> PIP2{@membrane} by PTEN", "z: PIP2{@membrane} -> PIP3 by PI3K"),
         "k/(1+subj_0)",
         {"inhibited_by": ["PTEN"]}),
        (("k: A{-pS1} -> A{pS1} by K", "h: A{pS1} -> A{-pS1} by P", "d: A{pS1} is degraded"),
         "k*subj_0/(1+subj_1)", {"activated_by": ["K"], "inhibited_by": ["P"]}),
      ]],
    # round thirty-five: a way back spelt with the start state; a second kinase beside a
    # conversion; a reaction taking the state it turns from; a true second source.
    *[(*_folded(rows, law), {"implied": implied}) for rows, law, implied in [
        (("q: PIP3 -> PIP2{-pS1} by PTEN", "p: PIP2 -> PIP3 by PI3K"), "k/(1+subj_0/K)",
         {"inhibited_by": ["PTEN"]}),
        (("k: A{-pS1} -> A{pS1} by K", "j: J phosphorylates A at S1", "d: A{pS1} is degraded"),
         "k*(subj_0+enz_1)", {"activated_by": ["K", "J"]}),
        (("q: PP dephosphorylates S at S1", "p: K phosphorylates S at S1"), "k*enz_1/(1+enz_0)",
         {"inhibited_by": ["PP"], "activated_by": ["K"]}),
        (("q: A{-pS1} -> X by P", "p: X -> A{pS1} by K"), "k*subj_0", {"activated_by": ["P"]}),
        (("c: M{@cytoplasm} -> M{@nucleus} by K", "d: M moves from nucleus to plasma_membrane"),
         "k*subj_0", {"activated_by": ["K"]}),
        (("c: M -> nothing by E", "d: D decreases M"), "k*(1+subj_0)", {"activated_by": ["E"]}),
        (("x: D inhibits E", "e: E decreases M"), "k/(1+subj_0)", {"inhibited_by": ["D"]}),
        # Two ways to one form, no loop; two isozymes; an enzyme cycle of three steps; a loop
        # using ATP up.
        (("a: S{-pS1} -> S{pS1} by K1", "c: S{-pS1} -> S{pS1} by K2", "d: S{pS1} is degraded"),
         "k*(subj_0+subj_1)", {"activated_by": ["K1", "K2"]}),
        (("a: GLC -> G6P by HK1", "c: GLC -> G6P by HK2", "g: G6P -> F6P by GPI"),
         "k*(subj_0+subj_1)*subj_2", {"activated_by": ["HK1", "HK2", "GPI"]}),
        (("a: E + S -> ES", "b: ES -> EP", "c: EP -> E + P", "z: P is degraded"), "k", {}),
        (("a: A + ATP -> B + ADP by E", "b: B -> C by F", "c: C -> A by G",
          "d: ADP is degraded"), "k*subj_0*subj_1*subj_2", {"activated_by": ["E", "F", "G"]}),
      ]],
    # Composed by their stoichiometric matrix: near-mirrors into their net (PFK's and FBP1's into
    # `ATP -> ADP`); drains, competitors and ways back of what the reaction takes driving it; a
    # state left unwritten taking every form, so no step; a catalyst going round or taking part,
    # read or not; whole molecules of each.
    *[(*_folded(rows, law, apart=apart), {}) for rows, law, apart in [
        (("q: F16BP -> F6P by FBP1", "p: F6P + ATP -> F16BP + ADP by PFK"), "k/(1+subj_0/K)", []),
        (("a: PIP3 -> PIP2 + PI by PTEN", "p: PIP2 -> PIP3 by PI3K"), "k", []),
        (("a: PIP3 + H -> PIP2 by PTEN", "p: PIP2 -> PIP3 by PI3K"), "k", []),
        (("a: S + P -> I by E", "p: I -> P by K"), "k", []),
        (("p0: PIP2 + ATP -> PIP3 + ADP by PI3K", "q: PIP3 -> PIP2 by PTEN",
          "x: PIP3 activates PDK1", "a: PDK1 phosphorylates AKT at T308"), "k*subj_0*(1+subj_1)",
         []),
        (("g: G3P + NAD -> BPG + NADH by GAPDH", "l: PYR + NADH -> LAC + NAD by LDH"), "k*subj_1",
         []),
        (("q: S{pS1} -> S{-pS1} by PP", "p: S{-pS1} + ATP -> S{pS1} + ADP by K"), "k/(1+subj_0)",
         []),
        (("q: S{pS1} -> S{-pS1} + PI by PP", "p: K phosphorylates S at S1"), "k/(1+subj_0)", []),
        (("a: X + NAD -> Y + NADH by E1", "b: Y + NADH -> Z + NAD by E2"), "k*subj_1", []),
        (("y: PIP3 -> PIP2{@membrane} by PTEN", "z: PIP2 -> PIP3 by PI3K"), "k/(1+subj_0)", []),
        *[(("q: P dephosphorylates S at S1", drain, "p: K phosphorylates S at S1"), law, [])
          for drain, law in (("d: S{-pS1} is degraded", "k/(1+enz_0)"),
                             ("c: S{-pS1} -> W", "k*obj_from/(1+enz_0)"))],
        (("d: X decreases S", "p: S -> P by K"), "k/(1+subj_0)", []),
        (("d: X decreases B", "a: A -> B by U", "p: B becomes C"), "k*subj_1/(1+subj_0)", []),
        (("d: B -> W by X", "a: A -> B by U", "p: B becomes C"), "k*subj_1/(1+subj_0)", []),
        *[(("b: X binds K", drain, "p: X{!K} autophosphorylates at Y1"), "k*members_1_0/(1+subj/K)",
           []) for drain in ("d: D decreases X{!K}", "d: D decreases K{!X}")],
        (("c: M -> N by E", "d: M is degraded"), "k/(1+subj_0)", []),
        (("c: M -> N by E", "d: D decreases M"), "k/(1+subj_0)", []),
        (("b: IKB binds NFKB binds P", "m: NFKB{~IKB, !P} moves from cytoplasm to nucleus"),
         "k*members_2_0/(1+members_0_0)", []),
        (("a: GLC -> G6P by HK1", "c: GLC -> G6P by HK2", "g: G6P -> F6P by GPI"), "k", []),
        (("a: K1 phosphorylates S at S1", "c: K2 phosphorylates S at S1", "d: S{pS1} is degraded"),
         "k*enz_0", []),
        (("k: A -> A{pS1} by K", "h: A{pS1} -> A{-pS1} by P", "d: A{pS1} is degraded"),
         "k*subj_0*subj_1",
         []),
        (("k: A -> A{activity:on} by K", "x: X inhibits A", "d: A{activity:on} is degraded"),
         "k*subj_0*subj_1", []),
        (("c: M -> M{@nucleus} by K", "d: M moves from nucleus to plasma_membrane"), "k*subj_0",
         []),
        (("a: A becomes B", "b: A phosphorylates B at S1"), "k", []),
        (("a: E + S -> ES", "b: ES -> E + P", "z: P -> Q by E"), "k", []),
        (("a: S -> M by E{pS1}", "p: M + E -> B"), "k",
         [("q: Q phosphorylates E at S1", "indra_default")]),
        (("a: Y -> B + E", "z: B -> D by E"), "k", []),
        (("a: K -> E by K", "z: E -> B"), "k", []),
        (("x: C activates B", "z: B decreases B"), "k*(1+subj_0)", []),
        (("a: A{pS1} phosphorylates A at T2", "z: A{pT2} -> B"), "k",
         [("q: K phosphorylates A at S1", "indra_default")]),
        (("c: D + A -> C", "z: C -> A by A"), "k", []),
        (("c: E + S -> ES", "z: ES -> E + P by E"), "k", []),
        (("x: D inhibits A", "z: C -> A by A"), "k*subj_0", []),
        (("a: Q -> P + S", "b: S -> P", "c: P -> Z"), "k", []),
        (("b: S -> P", "a: Q -> P + S", "c: P -> Z"), "k", []),
        (("a: Q -> P + S", "b: S becomes P", "c: P is degraded"), "k", []),
        *[(rows, "k", []) for rows in [
            ("a: S{-pS1} + S{-pS1} -> S{pS1}", "b: S moves from cytoplasm to nucleus",
             "c: S{pS1, @nucleus} becomes P"),
            ("b: S moves from cytoplasm to nucleus", "a: S{-pS1} + S{-pS1} -> S{pS1}",
             "c: S{pS1, @nucleus} becomes P")]],
        (("a: F16BP -> DHAP + G3P by ALDO", "t: DHAP -> G3P by TPI",
          "g: G3P + NAD -> BPG + NADH by GAPDH"), "k*subj_0*subj_1", []),
        (("a: Y -> B + C", "b: C -> A", "z: A + B -> D"), "k", []),
      ]],
    # Two A taken, one given back: `A -> nothing` a turn; and its mirror, `B -> nothing`, P's
    # step turning with it.
    (*_folded(("x: A + A -> B", "z: B -> A"), "k"), {}),
    (*_folded(("q: B -> A by P", "p: A + A -> B by K"), "k*subj_0"),
     {"implied": {"activated_by": ["P"]}}),
    # A source of what the reaction takes, beside an activation, drives it as its way back.
    (*_folded(("a: Q increases S", "b: P activates S", "c: S{activity:on} is degraded"),
               "k*subj_0*subj_1"),
     {"implied": {"activated_by": ["Q", "P"]}}),
    # round thirty-eight: a ping-pong or a relay written in states before a further row, each
    # half-step turning with it; the second kinase of what a row apart reads; the start forms
    # spelt where another row turns them back.
    *[(*_folded(rows, law, apart=apart), {"implied": implied})
      for rows, law, apart, implied in [
        (("a: E{-pS1} + A -> E{pS1} + P", "c: E{pS1} + B -> E{-pS1} + Q", "d: Q is degraded"),
         "k", [], {}),
        (("a: HK{-pH1} + ATP -> HK{pH1} + ADP", "b: HK{pH1} + RR{-pD1} -> HK{-pH1} + RR{pD1}",
          "x: RR{pD1} increases GENE"), "k*obj_from_0_0*obj_from_1_0*obj_from_1_1", [],
         {"activated_by": ["HK", "ATP", "RR"]}),
        (("j: J phosphorylates S at S1", "p: K phosphorylates S at S1"), "k*enz_0",
         [("q: S{pS1} phosphorylates M at S2", "indra_default")], {"activated_by": ["J"]}),
        (("k: K phosphorylates S{-pS2} at S1", "j: J phosphorylates S{pS1} at S2",
          "q: PP dephosphorylates S{pS2} at S1"), "k*enz_0*enz_1", [],
         {"activated_by": ["K", "J"]}),
        (("a: R{-pY1} binds L", "b: K phosphorylates R{!L} at Y1",
          "z: R{!L, pY1} -> R{pY1} + L"), "k*enz", [], {"activated_by": ["K"]}),
        (("a: K binds S{-pS1}", "z: K{!S} -> K{~S} + S{pS1, ~K}"), "k", [], {}),
      ]],
    # round thirty-eight, after: a way back with no subject, on the substrate's path or the
    # catalyst's, left to the constant; a binding written as a conversion, read by what it takes.
    *[(*_folded(rows, law), {"implied": implied}) for rows, law, implied in [
        (("k: K phosphorylates S at S1", "d: S{pS1} -> S{-pS1}", "p: S{pS1} is degraded"),
         "k*enz_0", {"activated_by": ["K"]}),
        (("x: SOS activates RAS", "d: RAS{activity:on} -> RAS{activity:off}",
          "p: RAS{activity:on} activates RAF"), "k*subj_0", {"activated_by": ["SOS"]}),
        (("a: EGF{~EGFR} + EGFR{~EGF} -> EGFR{!EGF}", "p: EGFR{!EGF} phosphorylates SHC at Y317"),
         "k*obj_from_0_0", {"activated_by": ["EGF"]}),
      ]],
    # round thirty-nine: a source of the catalyst going round, as `by` it; a complex named any
    # way; four bindings; a phosphorylation before a bond; an unspelt move's round trip; ways back
    # with no subject; a detour no step; a product a row apart takes; a dotted partner; a bound
    # product's free form made apart; a near-mirror way back; a second source read; a spelt step.
    *[(*_folded(rows, law, apart=apart), {"implied": implied})
      for rows, law, apart, implied in [
        (("a: K phosphorylates E at S1", "b: E{pS1} + S -> ES", "z: ES -> E{pS1} + P"), "k*enz", [],
         {"activated_by": ["K"]}),
        (("b: CALM binds CAMK", "a: CAMK{!CALM} + S -> ES", "d: ES -> CAMK{!CALM} + P"),
         "k*members_0_0", [], {"activated_by": ["CALM"]}),
        (("a: X increases K", "b: K + S -> KS", "z: KS -> K + P"), "k*subj", [],
         {"activated_by": ["X"]}),
        (("a: E + S -> AA", "c: AA -> E + S{pS1}", "z: S{pS1} -> P"), "k", [], {}),
        (("a: S binds L1", "b: S binds L2", "c: S binds L3", "d: S binds L4",
          "z: S{!L1, !L2, !L3, !L4} -> P"), "k", [], {}),
        (("a: K phosphorylates A at S1", "z: A{pS1} + B -> A{pS1, !B}"), "k*enz", [],
         {"activated_by": ["K"]}),
        (("a: S moves from cytoplasm to nucleus", "b: K phosphorylates S{@nucleus} at S1",
          "c: S{@nucleus, pS1} moves from nucleus to cytoplasm", "z: S{pS1, @cytoplasm} -> P"),
         "k*enz", [], {"activated_by": ["K"]}),
        (("d: S{pS1} -> S{-pS1}", "p: K phosphorylates S at S1"), "k*enz_1", [],
         {"activated_by": ["K"]}),
        (("d: RAS{gtpbound:on} -> RAS{gtpbound:off}", "g: SOS is a GEF for RAS"), "k*gef_1", [],
         {"activated_by": ["SOS"]}),
        (("k: K phosphorylates S at S1", "d: S{pS1} -> S{-pS1}",
          "j: J phosphorylates S{-pS1} at S2", "p: S{pS2} is degraded"), "k*enz_2/(1+enz_0)", [],
         {"inhibited_by": ["K"], "activated_by": ["J"]}),
        (("k: K phosphorylates S{-pS2} at S1", "j: J phosphorylates S{pS1} at S2",
          "q: PP dephosphorylates S{pS2} at S1"), "k*enz_0*enz_1",
         [("x: S{-pS1, pS2} is degraded", "indra_default")], {"activated_by": ["K", "J"]}),
        (("r1: A.B binds C", "k: K phosphorylates C{!A.B} at S1", "r2: C{pS1} -> X"), "k*enz", [],
         {"activated_by": ["K"]}),
        (("p: PIP2 -> PIP3 + H by PI3K", "q: PIP3 -> PIP2 by PTEN", "x: PIP3 activates PDK1",
          "a: PDK1 phosphorylates AKT at T308"), "k*subj_0/(1+subj_1/K)",
         [("y: PIP2 activates Y", "indra_default")],
         {"activated_by": ["PI3K"], "inhibited_by": ["PTEN"]}),
        (("j: GLC + ATP -> G6P + ADP", "p: GLC -> G6P by HK2"),
         "k*subj*(1+obj_from_0_0*obj_from_1_0/K)", [], {"activated_by": ["ATP", "HK2"]}),
        (("r1: C -> D{pS2}", "r2: K phosphorylates D{pS2} at S1"), "k", [], {}),
        # Each other's way back with no subject, left to the constant, however the binding of
        # Michaelis-Menten is spelt.
        (("a: E + S -> ES", "r: ES -> E + S", "d: ES -> E + P"), "k", [], {}),
        (("a: E binds S", "r: E{!S} -> E{~S} + S{~E}", "c: E{!S} -> E{~S} + P"), "k", [], {}),
        (("a: S binds E", "r: E{!S} -> E{~S} + S{~E}", "c: E{!S} -> E{~S} + P"), "k", [], {}),
        (("b: R binds L", "u: R{!L} -> R{~L} + L{~R}", "p: R{!L} phosphorylates S at S1"),
         "k*members_1_0", [], {"activated_by": ["L"]}),
        (("b: L binds R", "u: R{!L} -> R{~L} + L{~R}", "p: R{!L} phosphorylates S at S1"),
         "k*members_0_0", [], {"activated_by": ["L"]}),
        (("r: CA moves from endoplasmic_reticulum to cytoplasm",
          "s: CA moves from cytoplasm to endoplasmic_reticulum",
          "x: CA{@cytoplasm} activates CAMK2", "p: CAMK2 phosphorylates S at S1"), "k*agent_0",
         [], {"activated_by": ["CA"]}),
        (("a: A becomes Y", "b: Y becomes A", "c: A becomes B"), "k", [], {}),
        (("a: A -> B", "b: B -> A"), "k", [], {}),
        (("d: ES -> E + S{pS1}", "a: E + S -> ES"), "k", [], {}),
        (("a: S{-pS1} + ATP -> S{pS1} + ADP by K", "d: S{pS1} + ADP -> S{-pS1} + ATP",
          "p: S{pS1} -> P by E"), "k*subj_0*subj_2", [], {"activated_by": ["K", "E"]}),
        # A bond the last row leaves unwritten, so taking the form its way back makes.
        (("q: B -> A{!X} by P", "p: A -> B by K"), "k/(1+subj_0)", [],
         {"inhibited_by": ["P"]}),
        # A catalyst's way back with no subject, beside its step, left to the constant.
        (("a: E{-pS1} + A -> E{pS1} + P by Z", "x: E{pS1} + P -> E{-pS1} + A",
          "c: E{pS1} + B -> E{-pS1} + Q"), "k*subj_0", [], {"activated_by": ["Z"]}),
      ]],
    # round forty: a catalyst a step gives back, read after it; a way back with no subject driving
    # nothing a rate reads; a catalyst given back only in a form the row feeding it takes.
    *[(*_folded(rows, law), expect) for rows, law, expect in [
        (("a: E + S -> ES", "d: ES -> E + P", "r: P -> Q"), "k*obj_from_0_0",
         {"implied": {"activated_by": ["E"]}}),
        (("a: E binds S", "d: E{!S} -> E{~S} + S{~E}", "p: E{~S} + S{~E} -> P"),
         "k/(1+obj_from_0_2/K)", {"implied": {}, "ways": {"E": -1, "S": 0}}),
        (("k: A + X{-pS1} -> B", "j: B + C -> D + X{pS1}", "x: X{pS1} activates Y",
          "p: Y phosphorylates M at S1"), "k*obj_from_0_0*obj_from_1_0*obj_from_1_1",
         {"implied": {"activated_by": ["A", "X", "C"]}}),
        # A release turning a site the binding did not: no way back of it.
        (("a: E binds S{-pS1}", "d: E{!S} -> E{~S} + S{pS1, ~E}",
          "p: S{pS1} phosphorylates T at Y5"), "k*members_0_0",
         {"implied": {"activated_by": ["E"]}}),
        (("a: ERK binds RSK", "d: ERK{!RSK} -> ERK{~RSK} + RSK{pS380, ~ERK}",
          "p: RSK{pS380} phosphorylates BAD at S112"), "k*members_0_0",
         {"implied": {"activated_by": ["ERK"]}}),
        # A step's catalyst, the rate's to read or not, what the steps make or not.
        (("a: A20 inhibits IKK", "p: IKK phosphorylates IKB at S32", "d: IKB{pS32} is degraded"),
         "k/(1+subj_0/K)", {"implied": {"inhibited_by": ["A20"]}}),
        *[(rows, "k", {"implied": {}}) for rows in [
            ("a: P -> S by S", "d: S becomes K"),
            ("b: S increases P", "a: P -> S", "d: S becomes K"),
            ("a: A increases A", "d: A becomes B"),
            ("a: A increases A", "d: P phosphorylates A at S1"),
            ("a: A -> B by C", "d: B -> C"), ("a: A -> B by B", "d: B -> C"),
            ("a: A -> B", "b: B -> C by E", "c: C -> D + E", "d: D -> F")]],
    ]],
    # A drain on the substrate folds nothing away another row takes; a catalyst a bond takes and
    # gives back is no step's, as the complex spelt out.
    *[(*_folded(rows, law, apart=[(apart, "indra_default")]), {"implied": implied})
      for rows, law, apart, implied in [
        (("b: P dephosphorylates K at S1", "c: K{pS1} -> E by A"), "k*subj/(1+enz)",
         "q: Q phosphorylates K at S1", {"inhibited_by": ["P"], "activated_by": ["A"]}),
        (("b: K{pS1} -> K{-pS1} by P", "c: K{pS1} -> E by A"), "k*subj_1/(1+subj_0)",
         "q: Q phosphorylates K at S1", {"inhibited_by": ["P"], "activated_by": ["A"]}),
        *[((bind, "b: A moves from cytoplasm to nucleus", free,
            "d: A{@nucleus} phosphorylates S at T2"), law, "q: Q phosphorylates C at S1", implied)
          for bind, free, law, implied in [
              ("a: A binds C", "c: A{!C} -> C + E{pT2}", "k/(1+members_1_0)",
               {"inhibited_by": ["C"]}),
              ("a: A + C -> AC", "c: AC -> C + E{pT2}", "k*agent_1/(1+obj_from_1_0)",
               {"activated_by": ["A"], "inhibited_by": ["C"]})]]]],
    # What the reaction takes, read against mass action or not, claims no sign; the last row's own
    # catalyst read as the row turning it reads it.
    *[(*_folded(rows, law), {"implied": implied, "derived": {}, "ways": {}})
      for rows, law, implied in [
        (("a: S -> I by E", "p: I -> B by K"), "k*subj_0/(obj_from_0_0*(1+obj_from_0_0))",
         {"activated_by": ["E"]}),
        (("a: S + C -> I by E", "p: I -> B by K"), "k*subj_0/(obj_from_1_0*(1+obj_from_1_0))",
         {"activated_by": ["E"]}),
        (("r1: E activates E", "r2: E phosphorylates A at T1"), "k*subj_0",
         {"activated_by": ["E"]}),
        (("a: S{-pS1} -> S{pS1} by B", "b: S{pS1} -> E", "c: S{pS1} -> C + A"), "k*subj",
         {"activated_by": ["B"]}),
        (("x: X -> K", "a: K -> B", "b: B -> E + K{pS1}", "c: E phosphorylates A at S1"),
         "k*obj_from_0", {"activated_by": ["X"]})]],
    (*_folded(("a: A inhibits K", "b: K{activity:on} + A -> E", "c: E -> K + C{pS1}",
               "d: E is degraded"),
              "k/(1+subj)"), {"implied": {}, "derived": {}}),
    # A drain driven by what it takes, or, of what a row makes, by what drives that; a source of
    # what a step takes, and a catalyst bound to what the reaction goes through.
    *[(*_folded(rows, law), {"implied": implied, "derived": derived})
      for rows, law, implied, derived in [
        (("d: IKB is degraded", "b: IKB binds NFKB",
          "m: NFKB{~IKB} moves from cytoplasm to nucleus"), "k/(1+members_0_1/K)",
         {"inhibited_by": ["IKB"]}, {}),
        (("b: X binds K binds Y", "p: K{~X} phosphorylates S at S1"), "k/(1+members_0_0)",
         {"inhibited_by": ["X"]}, {}),
        (("q: P dephosphorylates S at S1", "c: S{-pS1} -> W", "p: K phosphorylates S at S1"),
         "k/(1+enz_0)", {"inhibited_by": ["P"]}, {}),
        (("y: S binds E", "a: P -> S by E{!S}", "d: S becomes K"), "k*members_1_0",
         {"activated_by": ["E"]}, {}),
        (("t: T increases A", "a: A -> B by U", "p: B phosphorylates S at S1"),
         "k*subj_0*subj_1", {"activated_by": ["T", "U"]}, {}),
        (("t: T increases A", "a: A -> B", "p: B phosphorylates S at S1"), "k*subj",
         {"activated_by": ["T"]}, {})]],
    (*_folded(("a: A1 -> B1", "x: B1 activates E", "p: B1 -> C1 by E"), "k/(1+obj_from_0_0/K)"),
     {"implied": {}, "derived": {}}),
    # A loop's rows read: what makes M{pS1} by K, what it does back by M.
    *[(*_folded(("a: K phosphorylates M at S1", "b: M{pS1} inhibits K",
                 "r: M{pS1} phosphorylates E at S2"), law), {"implied": implied})
      for law, implied in (("k*enz_0*(1+sub_0)", {"activated_by": ["K", "M"]}),
                           ("k*enz_0*sub_0", {"activated_by": ["K", "M"]}))],
    (*_folded(("r0: MDM2 inhibits P53", "r1: P53 increases MDM2", "r2: P53 increases BAX"),
              "k*subj_2"), {"implied": {"activated_by": ["P53"]}}),
    # An input the reaction takes, a direction not shown claimed nothing of, and a reactant
    # catalysing it left to mass action.
    ([(("x: A inhibits E", "r: E phosphorylates A at S1"), "fold")],
     [_rate_of("Phosphorylation", "piecewise(k*sub, sub < K, 2*k*sub)", "k", "K")],
     {"implied": {}, "ways": {"A": None}}),
    (*_folded(("a: D -> A by K", "b: A + B -> D + C by B"), "k"),
     {"implied": {}, "ways": {"B": 1}}),
    ([(("a: EGFR binds EGF", "z: EGFR{!EGF} binds EGFR{!EGF}"), "fold")],
     [_rate_of("Complex", "k", "k")], {}),
])
def test_a_chain_builds_as_a_fuzz_round_found_it_should(rows, definitions, expect):
    """It records the inputs ``implied``, the kinds ``derived`` and the readings' ``ways``
    each case gives."""
    emissions = _build(rows, *definitions)
    if expect:
        end = _end(emissions)
        seen = {"implied": _kinds(end), "derived": end.derived,
                "ways": {r["agent"]: r["way"] for r in (end.rate or {}).get("coefficients", ())}}
        assert {k: seen[k] for k in expect} == expect


@pytest.mark.parametrize("rows, scheme, steps, kinds", [
    (("a: RAF phosphorylates MEK at S218", "b: MEK{pS218} phosphorylates ERK at T185"),
     "ERK(T185='u') >> ERK(T185='p') @ k*amount(enz_{a})", "b", {"activated_by": ["RAF"]}),
    (("i: A -> B by E", "a: B -> C by K"), "A() >> C() @ k*amount(subj_{a})", "ai",
     {"activated_by": ["K"]}),
    (("h: GLC -> G6P by HK1", "g: GLC -> G6P by HK2"), "GLC() >> G6P() @ k*amount(subj_{g})", "gh",
     {"activated_by": ["HK2"]}),
    (("u: U increases A", "b: A -> P by E", "p: A -> P by K"), "None >> P() @ k", "bpu", {}),
    (("g: G3P + NAD -> BPG + NADH by GAPDH", "l: PYR + NADH -> LAC + NAD by LDH",
      "m: OAA + NADH -> MAL + NAD by MDH1"),
     "G3P() + OAA() >> BPG() + MAL() @ k*amount(subj_{g})/(1+amount(subj_{l}))", "gm",
     {"activated_by": ["GAPDH"], "inhibited_by": ["LDH"]}),
    # A path leads on past a step making some of what the reaction does (NADH), not all of it.
    (("a: A + NAD -> D + NADH by E", "b: D activates F", "c: D + NAD -> B + NADH by F"),
     "A() + NAD() + NAD() >> B() + NADH() + NADH() @ k*amount(subj_{a})", "ac",
     {"activated_by": ["E"]}),
    # P undoes what the reaction makes, as PTEN does beside PI3K.
    (("j: J phosphorylates S at S2", "d: P dephosphorylates S{pS1} at S2",
      "p: K phosphorylates S{pS2} at S1"), "S(S1='u', S2='u') >> S(S1='p', S2='p') "
     "@ k*amount(enz_{j})*amount(enz_{p})/(1+amount(enz_{d}))", "jp",
     {"activated_by": ["J", "K"], "inhibited_by": ["P"]}),
    # A row on neither the reaction's way nor a path to it is refused.
    (("i: A -> B by E", "a: B -> C by K", "b: Y3 -> Y4 by L"), "A() >> C() @ k*amount(subj_{b})",
     None, r"no path leads from \['b'\]"),
])
def test_a_binding_answers_alike_in_any_order(rows, scheme, steps, kinds):
    """The reaction is the scheme's, never that of a row joined at some place."""
    for order in permutations(rows):
        at = {row.partition(":")[0]: i for i, row in enumerate(order)}
        built = ([(order, "fold")], _scheme(
            _row(order[-1])["statement"]["type"], scheme.format(**at), "k", policy="fold"))
        if steps is None:
            with pytest.raises(MechanismError, match=kinds):
                _build(*built)
            continue
        end = _end(_build(*built))
        assert ("".join(sorted(end.steps)), {k: sorted(v) for k, v in _kinds(end).items()}) == (
            steps, kinds)


@pytest.mark.parametrize("rows, law, reaction, implied", [
    # A loop changing nothing turns back the rows on the way through it is not on, in one row or
    # many, one with no subject left to the constant; with none on it, the rows driving it. The
    # composed reaction, `None` where it is not asked.
    (("c: F dephosphorylates S at S1", "a: K + S{-pS1} -> KS", "b: KS -> K + S{pS1}",
      "z: S{pS1} -> P"), "k/(1+enz_0)", "S -> P", {"inhibited_by": ["F"]}),
    (("a: K phosphorylates S at S1", "f: F + S{pS1} -> FS", "g: FS -> F + S{-pS1}",
      "z: S{pS1} -> P"), "k*enz/(1+obj_from_0_1)", "S -> P",
     {"activated_by": ["K"], "inhibited_by": ["F"]}),
    (("a: A -> B", "b: B -> C", "c: C -> A by F", "z: C -> P"), "k/(1+subj_2)", "A -> P",
     {"inhibited_by": ["F"]}),
    (("a: A -> B", "b: B -> C", "c: C -> D", "d: D -> A", "z: D -> P"), "k", "A -> P", {}),
    (("a: A -> B", "b: B -> C", "c: C -> D", "d: D -> B", "z: D -> P"), "k", "A -> P", {}),
    (("a: A -> B by E", "b: B -> C by F", "c: C -> A by G", "d: A -> P by K"),
     "k*subj_1*subj_2/(1+subj_0)", "B -> P",
     {"inhibited_by": ["E"], "activated_by": ["F", "G"]}),
    (("a: S -> I", "b: S -> J", "c: I -> J", "d: J -> K", "e: K -> I", "p: I -> P"), "k",
     "S -> P", {}),
    (("c: S -> SP by K", "x: SP -> SQ by L", "r: SQ -> S by PP", "d: SQ is degraded"),
     "k*subj_0*subj_1/(1+subj_2)",
     "S -> nothing", {"activated_by": ["K", "L"], "inhibited_by": ["PP"]}),
    (("a: K + S{-pS1} -> KS", "c: KS -> K + S{pS1}", "q: PP dephosphorylates S at S1",
      "d: S{pS1} is degraded"), "k/(1+enz)", "S -> nothing", {"inhibited_by": ["PP"]}),
    (("a: K1 phosphorylates S at S1", "b: K2 phosphorylates S{pS1} at S2",
      "c: K3 phosphorylates S{pS1, pS2} at S3", "f: F1 dephosphorylates S at S1",
      "g: F2 dephosphorylates S at S2", "z: S{pS1, pS2, pS3} -> P"),
     "k*enz_0*enz_1*enz_2/(1+enz_3)/(1+enz_4)",
     "S -> P",
     {"activated_by": ["K1", "K2", "K3"], "inhibited_by": ["F1", "F2"]}),
    (("q: A -> X by P", "p: X -> A{mut:V600E} by K"), "k*subj_0", "A -> A{mut:V600E}",
     {"activated_by": ["P"]}),
    # Side complexes and a competitor for a cofactor.
    (("a: E + S -> ES", "s: ES + S -> ESS", "t: ESS -> ES + S", "c: ES -> E + P"), "k",
     "S -> P", {}),
    (("a: E + S -> ES", "i: ES + I -> ESI", "j: ESI -> ES + I", "c: ES -> E + P"),
     "k/(1+obj_from_1_1)", "S -> P", {"inhibited_by": ["I"]}),
    # Its competitor takes what goes round; turned back, it gives back no more than it took.
    (("g: G3P + NAD -> BPG + NADH by GAPDH", "l: PYR + NADH -> LAC + NAD by LDH",
      "m: OAA + NADH -> MAL + NAD by MDH1"), "k*subj_0/(1+subj_1)",
     "G3P + OAA -> BPG + MAL",
     {"activated_by": ["GAPDH"], "inhibited_by": ["LDH"]}),
    (("p: ADP -> ATP by PK", "h: GLC + ATP -> G6P + ADP by HK1",
      "m: F6P + ATP -> F16BP + ADP by PFK"), "k*subj_0/(1+subj_1)", "F6P -> F16BP",
     {"activated_by": ["PK"], "inhibited_by": ["HK1"]}),
    # A loop beside the ways through, making something: what it takes from them or gives them.
    (("a: A -> B + X by E", "b: B -> C by F", "c: C -> A by G", "d: A -> P by K"),
     "k*subj_1*subj_2/(1+subj_0)", None,
     {"inhibited_by": ["E"], "activated_by": ["F", "G"]}),
    (("a: A -> B + X by E", "b: B -> C by F", "c: C -> A by G", "d: X is degraded"),
     "k*subj_0*subj_1*subj_2",
     None, {"activated_by": ["E", "F", "G"]}),
])
def test_every_cycle_builds(rows, law, reaction, implied):
    """Round forty: a loop is no claim of its own; where it changes nothing, its rows off the ways
    through the last row turn back those on them."""
    built, definitions = _folded(rows, law)
    end = _end(_build(built, *definitions))
    assert (reaction and said(end),
            _kinds(end)) == (reaction, implied)


_HK, _GPI = "h: GLC + ATP -> G6P + ADP by HK", "g: G6P -> F6P by GPI"


@pytest.mark.parametrize("rows, law, reaction, implied", [
    # A phosphatase in two rows written with bonds: its release frees MKP to bind more (down) and
    # ERK for MEK to turn again (up).
    (("k: MEK phosphorylates ERK at T185", "m: MKP binds ERK{pT185}",
      "n: MKP{!ERK} -> MKP{~ERK} + ERK{-pT185, ~MKP}",
      "e: ERK{pT185, ~MKP} phosphorylates ELK1 at S383"), "k*members_0_1*enz_0", None,
     {"activated_by": ["MEK"], "inhibited_by": ["MKP"]}),
    # A cofactor spelt as one molecule in two states signs as two molecules do.
    (("g: G3P + NAD{-pS1} -> BPG + NAD{pS1} by GAPDH",
      "l: PYR + NAD{pS1} -> LAC + NAD{-pS1} by LDH",
      "m: OAA + NAD{pS1} -> MAL + NAD{-pS1} by MDH1"), "k*subj_0/(1+subj_1)",
     "G3P + OAA -> BPG + MAL",
     {"activated_by": ["GAPDH"], "inhibited_by": ["LDH"]}),
    # A buffer or reservoir off the route, as its one-row version.
    (("a: A -> B by K", "x: B -> D by P", "y: D -> B by Q", "e: B -> C by J"),
     "k*subj_0*subj_2/(1+subj_1)", "A -> C",
     {"activated_by": ["K", "Q"], "inhibited_by": ["P"]}),
    (("a: A -> S", "d: S -> Dd", "e: Dd -> S", "z: S -> P"), "k", "A -> P", {}),
    ((_HK, "s: G6P -> G1P by PGM", "r: G1P -> G6P by PGM", _GPI), "k*subj_0*subj_1",
     "ATP + GLC -> ADP + F6P",
     {"activated_by": ["HK"], "modulated_by": ["PGM"]}),
    # A drain of the catalyst going round, read.
    (("a: E + S -> ES", "b: ES -> E + P", "d: E is degraded", "u: P -> Z"), "k*obj", "S -> Z",
     {"activated_by": ["E"]}),
    # A competing substrate: the catalyst going round optional beside it, recorded where read.
    (("a: E + S1 -> ES1", "b: E + S2 -> ES2", "d: ES2 -> E + P2", "c: ES1 -> E + P1"),
     "k*obj_from_0_0/(1+obj_from_1_1/K)", "S1 -> P1",
     {"inhibited_by": ["S2"], "activated_by": ["E"]}),
    # A co-product catalysing a later step; a binding's partner made with the last row's product.
    (("a: A -> B + E", "b: B -> C by E", "c: C -> D"), "k", "A -> D + E", {}),
    (("r1: EGF binds EGFR", "r0: EGFR{!EGF} -> EGFR{~EGF} + EGF{~EGFR}",
      "r2: EGFR{!EGF} autophosphorylates at Y1068"), "k", "EGF + EGFR -> EGFR{pY1068, !EGF}", {}),
    (("x: X activates E", "e: E{activity:on} + S -> ES", "f: ES -> E{activity:on} + P"), "k*subj",
     "S -> P", {"activated_by": ["X"]}),
    # A GAP in two rows beside a GEF row, as beside the GEF's conversion.
    (("g: SOS is a GEF for RAS", "b: NF1 binds RAS{gtpbound:on}",
      "h: NF1{!RAS} -> NF1{~RAS} + RAS{gtpbound:off, ~NF1}",
      "r: RAS{gtpbound:on, ~NF1} phosphorylates RAF at S338"), "k*members_0_1*gef", None,
     {"activated_by": ["SOS"], "inhibited_by": ["NF1"]}),
    # A phosphatase in two rows, read, as its one row; drained too.
    (("a: K phosphorylates S at S1", "f: F + S{pS1} -> FS", "g: FS -> F + S{-pS1}",
      "z: S{pS1} -> P"), "k*obj_from_0_1*enz", "S -> P",
     {"activated_by": ["K"], "inhibited_by": ["F"]}),
    (("a: K phosphorylates S at S1", "f: F + S{pS1} -> FS", "g: FS -> F + S{-pS1}",
      "d: F is degraded", "z: S{pS1} -> P"), "k*obj*enz", "S -> P",
     {"activated_by": ["K"], "inhibited_by": ["F"]}),
])
def test_a_chain_builds_as_round_forty_one_found_it_should(rows, law, reaction, implied):
    """Round forty-one."""
    built, definitions = _folded(rows, law)
    end = _end(_build(built, *definitions))
    assert (reaction and said(end),
            _kinds(end)) == (reaction, implied)


@pytest.mark.parametrize("rows, law, apart, match", [
    (("a: E + B -> ES", "b: ES -> E + B{pS1}", "z: B moves from cytoplasm to membrane"), "k", (),
     r"row 'a' .*: E, an input of it, is read nowhere"),
    (("a: E + S -> ES", "b: ES -> E + P", "d: E is degraded", "u: P -> Z"), "k", (),
     r"E, an input of it, is read nowhere: read it by its role \(`obj`\)"),
    # A loop making the product from another substrate is a second way, as its row alone is.
    (("g: G3P + NAD -> BPG + NADH", "l: X + NADH -> MAL + NAD", "m: OAA + NADH -> MAL + NAD"),
     "k*obj_from_0_1*obj_from_1_1", (),
     r"by row 'l', its rows do another way, `G3P \+ X -> BPG \+ MAL`"),
])
def test_a_chain_is_refused_as_round_forty_one_found_it_should_be(rows, law, apart, match):
    """Round forty-one."""
    built, definitions = _folded(rows, law, apart=apart)
    with pytest.raises(MechanismError, match=match):
        _build(built, *definitions)


_KS, _FS = "a: K phosphorylates S at S1", ("f: F + S{pS1} -> FS", "g: FS -> F + S{-pS1}")
_MM = ("a: E + S -> ES", "b: ES -> E + P", "d: ES is degraded", "u: P -> Z")
_GAP = ("n: N + R{gtpbound:on} -> NR", "m: NR -> N + R{gtpbound:off}", "g: G is a GEF for R",
        "z: R{gtpbound:on} -> P")
_GK = ("a: K + S{-pS1} -> KS", "b: KS -> K + S{pS1}", "c: P + S{pS1} -> PS",
       "d: PS -> P + S{-pS1}", "e: S{pS1} phosphorylates T at Y5")
_TO_NUCLEUS = "e: ERK{pT185} moves from cytoplasm to nucleus"


@pytest.mark.parametrize("rows, law, reaction, implied", [
    # The catalyst going round drained, given back by the last row; or in the complex drained.
    (("d: E is degraded", "a: E + S -> ES", "c: ES -> E + P"), "k*obj", "S -> P",
     {"activated_by": ["E"]}),
    (_MM, "k*obj_from_0_0*obj_from_1_0", "S -> Z", {"activated_by": ["E"]}),
    (_MM, "k*obj_from_1_0", "S -> Z", {}),
    ((_KS, *_FS, "d: FS is degraded", "z: S{pS1} -> P"), "k*obj_from_0_1*enz", "S -> P",
     {"activated_by": ["K"], "inhibited_by": ["F"]}),
    # A binding takes its members free of each other.
    (("p: PIP2 -> PIP3 by PI3K", "b: PIP3 binds AKT", "a: PDK1 phosphorylates AKT{!PIP3} at T308"),
     "k*subj_0", "AKT + PIP2 -> AKT{pT308, !PIP3}", {"activated_by": ["PI3K"]}),
    # Of a reaction making nothing, a row taking all the last row takes is a second way of it, one
    # taking what a step takes a drain.
    (("a: D -> B by J", "b: K decreases B", "c: E decreases B"), "k*(1+subj_1)", "D -> nothing",
     {"activated_by": ["K"]}),
    (("a: E + S -> ES", "x: X decreases E", "d: ES is degraded"), "k/(1+subj)", "E + S -> nothing",
     {"inhibited_by": ["X"]}),
    # A competitor for a cofactor, making of the products the spent one alone.
    (("a: X + ATP -> Y + ADP by E", "p: F6P + ATP -> F16BP + ADP by PFK"), "k/(1+subj_0)", None,
     {"inhibited_by": ["E"]}),
    (("a: C{-pS1} + ATP -> C{pS1} + ADP by G", "b: A{-pS1} + ATP -> A{pS1} + ADP by F"),
     "k/(1+subj_0)", None, {"inhibited_by": ["G"]}),
    # A source of a cofactor going round drives the step it turns, not what the first makes.
    (("a: C + NAD -> D + NADH by G", "b: B + ATP -> A + ADP by H", "c: E increases ATP",
      "d: D + ADP -> B + ATP by F"), "k*(1+subj_2)", "C + NAD -> A + NADH",
     {"activated_by": ["E"]}),
    # A control row on the catalyst of a two-row phosphatase, signed as on its one row.
    ((_KS, "f: F{activity:on} + S{pS1} -> FS", "g: FS -> F{activity:on} + S{-pS1}",
      "x: X inhibits F", "z: S{pS1} -> P"), "k*subj_3*enz", "S -> P",
     {"activated_by": ["K", "X"]}),
    # A catalyst named apart from its plain name, going round or optional beside a competitor.
    ((_KS, "f: F.1 + S{pS1} -> FS", "g: FS -> F.1 + S{-pS1}", "z: S{pS1} -> P"),
     "k*obj_from_0_1*enz", "S -> P", {"activated_by": ["K"], "inhibited_by": ["F.1"]}),
    (("a: E.1 + S1 -> ES1", "b: E.1 + S2 -> ES2", "d: ES2 -> E.1 + P2", "c: ES1 -> E.1 + P1"),
     "k/(1+obj_from_1_1/K)", "S1 -> P1", {"inhibited_by": ["S2"]}),
    # A kinase or phosphatase in two rows before a move.
    (("a: MEK + ERK{-pT185} -> MEKERK", "k: MEKERK -> MEK + ERK{pT185}",
      "p: MKP dephosphorylates ERK at T185", _TO_NUCLEUS), "k/(1+enz_2)",
     "ERK{@cytoplasm} -> ERK{pT185, @nucleus}", {"inhibited_by": ["MKP"]}),
    (("k: MEK phosphorylates ERK at T185", "c: MKP3 + ERK{pT185} -> MKP3ERK",
      "p: MKP3ERK -> MKP3 + ERK{-pT185}", _TO_NUCLEUS), "k*enz_0/(1+obj_from_0_1)",
     "ERK{@cytoplasm} -> ERK{pT185, @nucleus}",
     {"activated_by": ["MEK"], "inhibited_by": ["MKP3"]}),
    # Cycles through complexes asking their enzymes, as their one rows.
    (_GK, "k*obj_from_0_0/(1+obj_from_0_2)", None, {"activated_by": ["K"], "inhibited_by": ["P"]}),
    (_GAP, "k*gef/(1+obj_from_0_0)", None, {"inhibited_by": ["N"], "activated_by": ["G"]}),
    # A complex used up whole, a homodimer made as `R binds R` makes it.
    (("a: R{~R} + R{~R} -> R{!R}", "z: R{!R} -> P"), "k", "R + R -> P", {}),
    (("a: A binds B", "b: B{!A} binds C", "c: C{!B} binds D", "z: D{!C} -> P"), "k",
     "A + B + C + D -> P", {}),
    (("a: R binds L", "b: R{!L} binds R{!L}", "d: R{!R} binds G", "z: G{!R} -> P"), "k",
     "G + L + L + R + R -> P", {}),
])
def test_a_chain_builds_as_round_forty_two_found_it_should(rows, law, reaction, implied):
    """Round forty-two."""
    built, definitions = _folded(rows, law)
    end = _end(_build(built, *definitions))
    assert (reaction and said(end),
            _kinds(end)) == (reaction, implied)


@pytest.mark.parametrize("rows, law, match", [
    (_MM, "k", r"E, an input of it, is read nowhere: read it by its role "
     r"\(`obj_from_0_0`\), or S by its \(`obj_from_1_0`\)"),
    ((_KS, *_FS, "d: FS is degraded", "z: S{pS1} -> P"), "k",
     r"F, an input of it, is read nowhere: read it by its role \(`obj_from_0_1`\)"),
    (_GAP, "k", "N, an input of it, is read nowhere"),
    (_GK, "k", r"K, an input of it, is read nowhere"),
])
def test_a_chain_is_refused_as_round_forty_two_found_it_should_be(rows, law, match):
    """Round forty-two."""
    built, definitions = _folded(rows, law)
    with pytest.raises(MechanismError, match=match):
        _build(built, *definitions)


_PTPN = ("c: LYN phosphorylates FCER1G at Y65", "a: PTPN6 binds FCER1G{pY65}",
         "d: PTPN6{!FCER1G} -> PTPN6{~FCER1G} + FCER1G{-pY65, ~PTPN6}",
         "p: FCER1G{pY65, ~PTPN6} is degraded")


@pytest.mark.parametrize("rows, law, reaction, implied", [
    # What a step gives back in part is drawn on, not what the steps make; a partner bound, or
    # held in a complex, is no molecule more.
    (("a: M + M -> D", "b: D -> M + X", "z: X -> P"), "k", "M -> P", {}),
    (("a: M + Q -> D", "b: D -> M + M + X", "z: X -> P"), "k", "Q -> M + P", {}),
    (("a: Z + Z -> ZZ", "b: ZZ -> Z + T by F", "p: T -> W by K"), "k*subj_1", "Z -> W",
     {"activated_by": ["F"]}),
    (("a: RD -> RT by SOS", "b: RT -> RD by GAP", "z: RT + RAF -> CX"),
     "k*(1+subj_0)/(1+subj_1)", "RAF + RD -> CX",
     {"activated_by": ["SOS"], "inhibited_by": ["GAP"]}),
    # A way back fed by another acts by nothing of its own.
    (_PTPN, "k/(1+members_0_1)", "FCER1G -> nothing", {"inhibited_by": ["PTPN6"]}),
    ((_PTPN[0], _PTPN[2], _PTPN[1], _PTPN[3]), "k/(1+members_0_2)", "FCER1G -> nothing",
     {"inhibited_by": ["PTPN6"]}),
    # A state one side of a conversion leaves unwritten, a partner's in the bond it makes too.
    (("a: S{-pS1} -> S{pS1} by K", "b: PP dephosphorylates S{-pT2} at S1", "p: S{pS1} increases G"),
     "k*subj_0/(1+enz)", None, {"activated_by": ["K"], "inhibited_by": ["PP"]}),
    (("a: DACT inhibits DVL", "z: DVL{activity:on} + AXIN -> AXIN{!DVL}"), "k/(1+subj)", None,
     {"inhibited_by": ["DACT"]}),
    (("a: DACT inhibits DVL", "z: DVL{activity:on} + AXIN -> DVL{activity:on, !AXIN}"),
     "k/(1+subj)", None,
     {"inhibited_by": ["DACT"]}),
    (("a: L + R -> R{!L}", "z: R{!L} phosphorylates S at S2"), "k*obj_from_0_0", None,
     {"activated_by": ["L"]}),
    (("a: X activates K", "z: S -> S{pS1} by K"), "k*(1+subj_0)", None, {"activated_by": ["X"]}),
    # A second source of the state a conversion makes last, or of its bond.
    (("a: KIN phosphorylates S at S1", "z: S{-pS1} -> S{pS1} by J"), "k*(1+enz)", None,
     {"activated_by": ["KIN"]}),
    (("a: KIN phosphorylates S at S1", "z: S -> S{pS1} by J"), "k*(1+enz)", None,
     {"activated_by": ["KIN"]}),
    (("a: L + R -> L{!R} by KIN", "z: L + R -> L{!R} by J"), "k*(1+subj_0)", None,
     {"activated_by": ["KIN"]}),
    # An isoenzyme after a step making two of what it takes.
    (("a: F16BP -> G3P + G3P by ALDO", "b: G3P -> BPG by GAPDH1", "p: G3P -> BPG by GAPDH2"),
     "k*subj_0*(1+subj_1)", "F16BP -> BPG + BPG", {"activated_by": ["ALDO", "GAPDH1"]}),
    # Two of a molecule joined: more of it leaves no less.
    (("x: X increases A", "b: A + A -> B by F", "p: A phosphorylates M at S1"),
     "k*subj_0/(1+subj_1)", None, {"activated_by": ["X"], "inhibited_by": ["F"]}),
    # A degraded molecule, read in a wider form than a row takes it in, lets go what it is bound to.
    (("c: K binds I{-pT14}", "d: J decreases I", "p: K{~I} phosphorylates S at S1"),
     "k*subj_1/(1+obj_1)", None, {"activated_by": ["J"], "inhibited_by": ["I"]}),
    # A way back of the last row, in two rows as in one; one taking any form is a source too.
    (("b: F + S{pS1} -> FS", "c: FS -> F + S{-pS1}", "p: K phosphorylates S at S1"),
     "k/(1+obj_from_0_0)", None, {"inhibited_by": ["F"]}),
    (("a: A -> B by J", "b: C -> A by Z", "p: B -> C by K"), "k/(1+subj_1)", "A -> C",
     {"inhibited_by": ["Z"]}),
    (("b: F + S{pS1} -> FS", "c: FS -> F + S{-pS1}", "x: F activates K",
      "p: K phosphorylates S at S1"), "k/(1+obj_from_0_0)", None, {"inhibited_by": ["F"]}),
    # Of rows undoing each other, the one joining molecules acts by what it joins on.
    (("b: S + X -> SX", "u: SX -> S + X", "p: S -> P by K"), "k/(1+obj_from_1_0)", None,
     {"inhibited_by": ["X"]}),
    (("b: K + X -> KX", "u: KX -> K + X", "p: S -> P by K"), "k/(1+obj_from_1_0)", None,
     {"inhibited_by": ["X"]}),
    (("b: X binds K", "u: K{!X} -> K{~X} + X{~K}", "p: K{~X} phosphorylates S at S1"),
     "k/(1+members_0_0)", None, {"inhibited_by": ["X"]}),
    (("a0: R is produced", "a: TF increases R", "d: R is degraded", "p: R increases PROT"),
     "k*subj_1", None, {"activated_by": ["TF"]}),
    # A cofactor spent alike, beside a change of its own, is no second way, but is shared.
    (("g: FCER1G{-pY65} + ATP -> FCER1G{pY65} + ADP by LYN", "b: SYK binds FCER1G{pY65}",
      "p: LAT{-pY132} + ATP -> LAT{pY132} + ADP by SYK{!FCER1G}"), "k*subj_0", None,
     {"modulated_by": ["LYN"]}),
    (("a: GLCA -> GLCB by HKA", "b: GLCB + NADPH -> GLCC + NADP by GPIA",
      "c: GLCC + NADPH -> GLCB + NADP by REVX", "p: GLCC -> LASTM by LASTE"),
     "k*subj_0*subj_1/(1+subj_2)", "GLCA + NADPH -> LASTM + NADP",
     {"activated_by": ["HKA", "GPIA"], "inhibited_by": ["REVX"]}),
    # The form a control row turns, made by a row before it.
    (("a: PDK1 phosphorylates AKT1 at T308", "b: MTOR activates AKT1{pT308}",
      "p: AKT1{activity:on} phosphorylates FOXO1 at T24"), "k*enz_0*subj", None,
     {"activated_by": ["PDK1", "MTOR"]}),
])
def test_a_chain_builds_as_round_forty_four_found_it_should(rows, law, reaction, implied):
    """Round forty-four."""
    built, definitions = _folded(rows, law)
    end = _end(_build(built, *definitions))
    assert (reaction and said(end),
            _kinds(end)) == (reaction, implied)


@pytest.mark.parametrize("rows, law, match", [
    # A row beside the reaction turning what it makes back into what it takes, of something else.
    (("a: ADP + ADP -> ATP + AMP", "b: ATP + GLC -> ADP + G6P", "z: AMP -> IMP"), "k",
     "taken back by row 'b', `ATP [+] GLC -> ADP [+] G6P`, which changes more than it does"),
    # One binding, from either partner, in either type.
    (("b: A binds D", "z: D binds A"), "k*(1+members_0_0)", "rows 'b' and 'z' are one statement"),
    (("b: A binds D", "z: A + D -> D{!A}"), "k*(1+members_0)",
     "rows 'b' and 'z' are one statement"),
    # A binding written as a conversion holds its own molecule back.
    (("b: S + S -> S{!S}", "z: J phosphorylates S{~S} at S1"), "k*(1+obj_from_0_0)",
     "by row 'b', S lowers its reaction"),
    # One spelling as another: the move is asked for beside either phosphatase.
    *[(("a: K phosphorylates S{@nucleus} at S1", "m: S moves from cytoplasm to nucleus", b,
        "p: S{pS1} increases G"), law, r"row 'm' .*: S, an input of it, is read nowhere")
      for b, law in [("b: PP dephosphorylates S at S1", "k*enz_0/(1+enz_2)"),
                     ("b: S{pS1} -> S{-pS1} by PP", "k*enz/(1+subj_2)")]],
    # The advice names what the binding leaves in the model, or what to bind apart.
    (("r0: MDM2 inhibits P53", "r1: P53 increases MDM2", "r2: P53 increases BAX"), "k",
     r"MDM2, an input of it, is read nowhere: read it by its role"),
    (("a: G -> H by E", "b: H inhibits E", "z: H -> L by F"), "k",
     r"row 'b' .*: H, an input of it, is read nowhere"),
    (("j: P is produced", "p: S -> P by K"), "k",
     r"row 'j' .*it acts by nothing a rate reads: bind it apart"),
    # Of rows undoing each other, the one joining molecules drives the reaction, by its partner.
    (("b: S + X -> SX", "u: SX -> S + X", "p: S -> P by K"), "k",
     r"row 'b' .*: X, an input of it, is read nowhere"),
    (("a: E + S -> ES", "i: ES + I -> ESI", "j: ESI -> ES + I", "c: ES -> E + P"), "k",
     r"row 'i' .*: I, an input of it, is read nowhere"),
    # Rows undoing each other that share nothing with the reaction.
    (("a: C + D -> CD", "b: CD -> C + D", "z: K phosphorylates S at S1"), "k",
     r"no path leads from \['a', 'b'\]"),
    # A row making the product from something else, whatever reads what it makes beside.
    (("a: A -> P + X", "b: X activates K", "z: S -> P by K"), "k*obj_from_0",
     "by row 'a', its rows do another way"),
    (("a: A -> P + K", "z: S -> P by K"), "k*obj_from_0",
     "by row 'a', its rows do another way"),
    (("a: GLC -> G6P by HK1", "z: GLC + ATP -> G6P + ADP by HK2"), "k*subj_0",
     "by row 'a', its rows do another way, `GLC -> G6P`"),
])
def test_a_chain_is_refused_as_round_forty_four_found_it_should_be(rows, law, match):
    """Round forty-four."""
    built, definitions = _folded(rows, law)
    with pytest.raises(MechanismError, match=match):
        _build(built, *definitions)


@pytest.mark.parametrize("rows, law, reaction, implied, seeds", [
    # An enzyme acts in the form its row writes: the mark another row leaves is its way out.
    (("a: AKT phosphorylates FOXO1{@nucleus} at T24",
      "b: FOXO1{pT24} moves from nucleus to cytoplasm", "z: FOXO1{@nucleus} increases G6PC"),
     "k*subj/(1+enz_0/K)", None, {"inhibited_by": ["AKT"], "activated_by": ["FOXO1"]},
     ["FOXO1{@nucleus}"]),
    (("a: GSK3B phosphorylates MYC at T58", "b: FBXW7 decreases MYC{pT58}",
      "z: MYC increases CCND2"), "k*subj_2/(1+enz_0*subj_1/K)", None,
     {"inhibited_by": ["GSK3B", "FBXW7"], "activated_by": ["MYC"]}, []),
    (("a: EGF activates EGFR", "d: CBL decreases EGFR{activity:on}",
      "z: EGFR phosphorylates GAB1 at Y627"), "k*(1+subj_0/K)/(1+subj_1)", None,
     {"activated_by": ["EGF"], "inhibited_by": ["CBL"]}, []),
    (("a: MTOR phosphorylates ULK1 at S757", "b: PRKAA1 activates ULK1{-pS757}",
      "z: ULK1 phosphorylates ATG13 at S318"), "k*(1+subj/K)/(1+enz_0/K)", None,
     {"inhibited_by": ["MTOR"], "activated_by": ["PRKAA1"]}, []),
    (("b: RAS binds RAF{-pS259}", "k: AKT phosphorylates RAF at S259",
      "z: RAF{!RAS} phosphorylates MEK at S218"), "k*members_0_0/(1+enz_1/K)", None,
     {"activated_by": ["RAS"], "inhibited_by": ["AKT"]}, []),
    # A partner of the form a row takes away.
    (("a: ATM phosphorylates TP53 at S15", "b: MDM2 binds TP53{-pS15}",
      "z: TP53{~MDM2} increases CDKN1A"), "k*subj*(1+enz_0/K)/(1+members_0_1/K)", None,
     {"activated_by": ["ATM", "TP53"], "inhibited_by": ["MDM2"]}, []),
    # A complex lost lets go no more of its members; one let go is bound again, no more than it was.
    (("b: KEAP1 binds NFE2L2", "c: CUL3 decreases NFE2L2{!KEAP1}",
      "z: NFE2L2{~KEAP1} increases HMOX1"), "k*subj_2/(1+members_0_0*subj_1/K)", None,
     {"inhibited_by": ["KEAP1", "CUL3"], "activated_by": ["NFE2L2"]}, []),
    (("a: NFKBIA{!RELA} -> RELA by IKBKB", "d: NFKBIA binds RELA",
      "e: RELA{~NFKBIA} moves from cytoplasm to nucleus"), "k*(1+subj/K)/(1+members_0_1/K)", None,
     {"activated_by": ["IKBKB"], "inhibited_by": ["NFKBIA"]}, []),
    (("a: IKBKB decreases NFKBIA{!RELA}", "d: NFKBIA binds RELA",
      "e: RELA{~NFKBIA} increases IL6"), "k*members_1_1*(1+subj_0/K)/(1+members_0_1/K)", None,
     {"activated_by": ["IKBKB", "RELA"], "inhibited_by": ["NFKBIA"]}, []),
    (("a: MDM2 binds TP53", "c: TP53{!MDM2} is degraded"), "k*members_0_0", "TP53 -> nothing",
     {"activated_by": ["MDM2"]}, []),
    # A row degrading what the reaction makes, or takes, is a drain, none of its steps.
    (("b: X binds K", "d: D decreases X{!K}", "p: X{!K} autophosphorylates at Y1"),
     "k*members_1_0/(1+subj/K)", "K + X -> X{pY1, !K}", {"inhibited_by": ["D"]}, []),
    (("a: L -> X by E", "b: X binds L", "c: X{!L} is degraded"), "k*subj_0", "L -> nothing",
     {"activated_by": ["E"]}, []),
    # A source and a sink are no loop.
    (("b: MTOR increases HIF1A", "c: VHL binds HIF1A", "d: HIF1A{!VHL} -> VHL"), "k*subj",
     "HIF1A -> nothing", {"activated_by": ["MTOR"]}, []),
    # A cosubstrate spared.
    (("b: GLC -> G6P by GCK", "c: GLC + ATP -> G6P by HK1", "z: F6P + ATP -> FBP by PFKM"),
     "k*(1+subj_0/K)/(1+subj_1/K)", None, {"activated_by": ["GCK"], "inhibited_by": ["HK1"]}, []),
    # The partner a modification's substrate is bound to.
    (("a: E decreases SC", "z: K phosphorylates S{!SC} at S1"), "k/(1+subj/K)", None,
     {"inhibited_by": ["E"]}, ["S{!SC}"]),
    # A row feeding the last row's molecule in a state that row does not turn is no product of it.
    (("a: K1 increases N", "c: K3 activates N", "z: K4 phosphorylates N{activity:on} at S1"),
     "k*subj_1", "nothing -> N{pS1, activity:on}", {"activated_by": ["K3"]}, []),
    (("a: MDM2 decreases TP53", "b: B -> TP53", "z: TP53 + DNA -> TP53{!DNA}"), "k/(1+subj/K)",
     "B + DNA -> DNA{!TP53}", {"inhibited_by": ["MDM2"]}, []),
    (("a: W activates C{!D}", "c: C{activity:on, !D} -> C{activity:on} + D"), "k*subj", None,
     {"activated_by": ["W"]}, ["C{!D}"]),
    # A phosphatase beside its kinase, before a binding of the form it makes.
    (("a: AKT1 phosphorylates BAD at S136", "b: PPP2CA dephosphorylates BAD at S136",
      "c: BAD{-pS136} + BCL2L1 -> BAD{-pS136, !BCL2L1}"), "k*(1+enz_1)/(1+enz_0)", None,
     {"activated_by": ["PPP2CA"], "inhibited_by": ["AKT1"]}, []),
    # A mutation a row makes is a step to the row taking it.
    (("a: A -> A{mut:V600E} by M", "z: K phosphorylates A{mut:V600E} at S1"), "k*subj",
     "A -> A{pS1, mut:V600E}", {"activated_by": ["M"]}, []),
    # Two molecules a row activates, joined.
    (("a: EGF activates EGFR",
      "b: EGFR{activity:on} + EGFR{activity:on} -> EGFR{activity:on, !EGFR}"), "k*subj", None,
     {"activated_by": ["EGF"]}, []),
    # A partner handed over, the complex written from the one that lets go.
    (("x: IKBA binds NFKB", "z: IKBA{!NFKB} + DNA -> NFKB{!DNA} + IKBA"), "k",
     "DNA + NFKB -> NFKB{!DNA}", {}, []),
    # A mark is carried on by the rows that leave it unwritten.
    (("a: MEK phosphorylates ERK{@cytoplasm} at T185", "m: ERK moves from cytoplasm to nucleus",
      "z: ERK{@nucleus, pT185} phosphorylates ELK1 at S383"), "k*enz_0", None,
     {"activated_by": ["MEK"]}, ["ERK{@cytoplasm}"]),
    (("a: K phosphorylates S at S1", "b: S binds R", "z: S{!R, pS1} phosphorylates M at S2"),
     "k*enz_0*members_1_1", None, {"activated_by": ["K", "R"]}, []),
    (("x: Y inhibits S{~R}", "b: S binds R", "z: S{!R} phosphorylates M at S2"),
     "k*members_1_1/(1+subj)", None, {"inhibited_by": ["Y"], "activated_by": ["R"]}, []),
    # What takes the substrate away holds the reaction back, beside a row turning it back or none.
    *[(("a: J decreases S", *way, "c: B phosphorylates S at S1"), law, None, implied, [])
      for way, law, implied in [
          ((), "k/(1+subj)", {"inhibited_by": ["J"]}),
          (("b: D dephosphorylates S at S1",), "k/(1+subj)/(1+enz_1)",
           {"inhibited_by": ["J", "D"]})]],
    (("a: C + D -> A", "b: P dephosphorylates D at S1", "c: K phosphorylates D at S1"),
     "k/(1+obj_from_0_0)/(1+enz_1)", None, {"inhibited_by": ["C", "P"]}, []),
    # A step raises the reaction, whatever enzyme it uses up.
    (("a: J phosphorylates KIT at Y703", "z: KIT{-pY703} phosphorylates KIT{pY703} at Y823"),
     "k*(1+enz_0)", "KIT -> KIT{pY703, pY823}", {"activated_by": ["J"]}, []),
    (("a: X -> Y by J", "z: Y -> Z by X"), "k*(1+subj_0)", "X -> Z", {"activated_by": ["J"]}, []),
    (("a: GLC -> G6P by HK1", "b: GLC -> G6P by HK2", "z: G6P activates CHREBP"),
     "k*(1+subj_0)*(1+subj_1)", None, {"activated_by": ["HK1", "HK2"]}, []),
])
def test_a_chain_builds_as_round_forty_five_found_it_should(rows, law, reaction, implied, seeds):
    """Round forty-five."""
    built, definitions = _folded(rows, law)
    end = _end(_build(built, *definitions, seeds=_seeds(*seeds)))
    assert (reaction and said(end),
            _kinds(end)) == (reaction, implied)


@pytest.mark.parametrize("rows, law, match", [
    # An enzyme acts in the form its row writes, not one another row leaves it in.
    (("a: RAF phosphorylates MEK at S218", "z: MEK phosphorylates ERK at T185"), "k*enz_0",
     r"no path leads from \['a'\]"),
    (("w: WEE1 phosphorylates CDK1 at Y15", "c: CDC25 dephosphorylates CDK1 at Y15",
      "z: CDK1 phosphorylates RB at S807"), "k*enz_1/(1+enz_0)",
     r"no path leads from \['w', 'c'\]"),
    (("m: J phosphorylates S{-pT5} at S1", "k: K phosphorylates S{pS1} at T5", "z: S{pS1} -> P"),
     "k*enz_0/(1+enz_1/K)", r"no path leads from \['k'\]"),
    (("g: SOS1 is a GEF for KRAS", "x: RAF1 binds KRAS{activity:on}",
      "z: RAF1{!KRAS} phosphorylates MEK1 at S218"), "k*gef*members_1",
     r"no path leads from \['g'\]"),
    # A step making a molecule off, with nothing turning it on.
    (("x: X inhibits C", "y: D -> C{activity:off} by Y", "z: C{activity:on} -> B"), "k/(1+subj_0)",
     r"the nearest they come is `C\{activity:on\} -> B`"),
])
def test_a_chain_is_refused_as_round_forty_five_found_it_should_be(rows, law, match):
    """Round forty-five."""
    built, definitions = _folded(rows, law)
    with pytest.raises(MechanismError, match=match):
        _build(built, *definitions)


@pytest.mark.parametrize("rows, law, reaction, implied, apart, seeds", [
    # A bond a step's row writes, and the last leaves out, is the substrate's; what a degradation
    # writes bound it lets go.
    (("p: IKK phosphorylates IKB{!NFKB} at S32", "z: IKB{pS32} is degraded"), "k*enz",
     "IKB{!NFKB} -> NFKB", {"activated_by": ["IKK"]}, ["b: NFKB binds IKB"], []),
    (("a: AXIN binds BCAT", "b: BCAT{!AXIN} binds BTRC", "z: BCAT{!BTRC} is degraded"), "k",
     "BCAT -> nothing", {}, [], []),
    (("a: R{-pY1} binds R{-pY1}", "p: R{!R} autophosphorylates at Y1", "z: R{pY1} is degraded"),
     "k", "R -> nothing", {}, [], []),
    # A bond, or a mark, the last row writes and an earlier leaves out is there before it.
    (("a: BTRC binds IKB{pS32}", "z: IKB{!BTRC, !NFKB} is degraded"), "k*members_0_0",
     "IKB{pS32, !NFKB} -> NFKB", {"activated_by": ["BTRC"]}, ["b: NFKB binds IKB"],
     ["IKB{pS32}"]),
    (("p: RAF phosphorylates MEK{!KSR} at S218", "z: MEK{pS218, !KSR} phosphorylates ERK at T185"),
     "k*enz_0*sub_0", None, {"activated_by": ["RAF", "MEK"]}, ["b: KSR binds MEK"], []),
    # A partner let go is read as the complex it left.
    (("b: PSM decreases IKB{!NFKB}", "c: NFKB{~IKB} increases IL6"), "k*subj_0*obj_0", None,
     {"activated_by": ["PSM", "IKB"]}, [], ["IKB{!NFKB}"]),
    # A step's complex coming apart uses none of it up, joined so or not.
    (("a: ACT activates X", "b: KSR binds RAF", "c: KSR{!RAF} binds MEK",
      "z: X phosphorylates MEK{!KSR} at S218"), "k*subj",
     "KSR + MEK + RAF -> MEK{pS218, !KSR{!RAF}}",
     {"activated_by": ["ACT"]}, [], []),
    # PI3K's step uses up no AKT{!PIP2}, which takes PIP2 marked or not.
    (("p: PI3K phosphorylates PIP2 at S3", "q: PTEN dephosphorylates PIP2 at S3",
      "b: PIP2{pS3} binds AKT", "t: PDK1 phosphorylates AKT{!PIP2} at T308"),
     "k*enz_0/(1+enz_1/K)", "AKT + PIP2 -> AKT{pT308, !PIP2{pS3}}",
     {"activated_by": ["PI3K"], "inhibited_by": ["PTEN"]}, [], []),
    # A conversion binding molecules takes them free, as `binds` does.
    (("b: PIP2 -> PIP3 by PI3K", "c: PIP3 + AKT -> PIP3{!AKT}",
      "z: PDK1 phosphorylates AKT{!PIP3} at T308"), "k*subj*enz",
     "AKT + PIP2 -> AKT{pT308, !PIP3}", {"activated_by": ["PI3K", "PDK1"]}, [], []),
    # A degradation is of what it takes away, whatever else a step makes.
    (("i: THIO inhibits NEP", "a: CTF -> AICD + AB by GSEC", "z: NEP decreases AB"),
     "k*subj_2/(1+subj_0/K)", "CTF -> AICD", {"inhibited_by": ["THIO"], "activated_by": ["NEP"]},
     [], []),
    (("b: K decreases A", "e: A{-pS1} is degraded"), "k*subj", None, {"activated_by": ["K"]}, [],
     []),
    # The M{pS1} that inhibits K stands for no J making it, the M that activates J does.
    (("a: M activates J", "i: J phosphorylates M at S1", "k: M{pS1} inhibits K",
      "z: K{activity:on} phosphorylates E at S2"), "k/(1+subj_0/K)", None, {"inhibited_by": ["M"]},
     [], []),
    # CBL takes EGFR away in both its states at once, so none pairs less while another stays.
    (("a: EGFR + EGFR -> EGFRD", "b: CBL decreases EGFR", "z: SRC phosphorylates EGFR at Y845"),
     "k*enz/(1+subj/K)", None, {"inhibited_by": ["CBL"], "activated_by": ["SRC"]}, [], []),
    # An enzyme free beside its own complex: the one lets go of nothing the other holds.
    (("a: EGF binds EGFR", "b: EGFR{!EGF} binds ERBB2",
      "z: ERBB2{!EGFR, -pY1248} -> ERBB2{!EGFR, pY1248} by EGFR"), "k*subj",
     "EGF + EGFR + ERBB2 -> ERBB2{pY1248, !EGFR{!EGF}}", {}, [], []),
    # A chain ending in a binding, which its scheme writes one way.
    (("p: JAK1 phosphorylates STAT3 at Y705", "d: STAT3{pY705} binds STAT3{pY705}"), "k*enz_0",
     "STAT3 + STAT3 -> STAT3{pY705, !STAT3{pY705}}", {"activated_by": ["JAK1"]}, [], []),
    (("c: PIP2 -> DAG + IP3 by PLCG", "b: IP3 binds IP3R"), "k*subj_0",
     "IP3R + PIP2 -> DAG + IP3{!IP3R}", {"activated_by": ["PLCG"]}, [], []),
    # Any activity spent tells nothing of the reaction.
    (("x: SOS is a GEF for RAS",
      "r: RAS{gtpbound:on} + D{activity:off} -> RAS{gtpbound:off} + D{activity:on}"),
     "k*(1+gef_0)", None, {"activated_by": ["SOS"]}, [], ["RAS{gtpbound:on}"]),
])
def test_a_chain_builds_as_round_forty_six_found_it_should(rows, law, reaction, implied, apart,
                                                           seeds):
    """Round forty-six."""
    built, definitions = _folded(rows, law, apart=[(row, "indra_default") for row in apart])
    end = _end(_build(built, *definitions, seeds=_seeds(*seeds)))
    assert (reaction and said(end),
            _kinds(end)) == (reaction, implied)


@pytest.mark.parametrize("rows, law, match", [
    # A row binding what every other takes bound or free changes nothing.
    (("a: KSR binds RAF", "b: KSR binds MEK", "z: RAF phosphorylates MEK{!KSR} at S218"), "k*enz",
     r"no path leads from \['a'\]"),
    (("a: MEK binds ERK", "b: MEK phosphorylates ERK at T185",
      "c: ERK moves from cytoplasm to nucleus",
      "z: ERK{pT185, @nucleus} phosphorylates ELK1 at S383"), "k*enz_1",
     r"no path leads from \['a'\]"),
    # Nor does a loss of another form than the one lost, nor a source of some of what is made.
    (("b: K decreases A{pS1}", "e: A{-pS1} is degraded"), "k*subj", r"no path leads from \['b'\]"),
    (("j: J increases P", "h: G increases ADP", "z: S + ATP -> P + ADP by K"),
     "k*subj_2*(1+subj_0/K)*(1+subj_1/K)", r"no path leads from \['j', 'h'\]"),
    (("j: J increases P", "l: L increases Q", "p: S -> P + Q by K"),
     "k*subj_2*(1+subj_0)*(1+subj_1)", r"no path leads from \['j', 'l'\]"),
    # M, active as K makes it, stands for no row of K, written so or not.
    (("a: K activates M", "b: M inhibits K", "z: M phosphorylates E at S2"), "k*enz",
     r"row 'a' folds .* K, an input of it, is read nowhere"),
])
def test_a_chain_is_refused_as_round_forty_six_found_it_should_be(rows, law, match):
    """Round forty-six."""
    built, definitions = _folded(rows, law)
    with pytest.raises(MechanismError, match=match):
        _build(built, *definitions)


def test_a_role_of_a_joint_scheme_is_what_its_row_writes():
    """`obj_from` of `A{activity:on} -> B` is A{activity:on}, which X's row makes: A goes in as X's
    `obj`."""
    def built(role: str) -> list:
        return _build([(("x: X activates A", "c: A{activity:on} -> B"), "fold")], _scheme(
            "Conversion", f"{role}() >> obj_to() @ k*amount(subj)", "k", policy="fold"))

    assert _kinds(_end(built("obj"))) == {"activated_by": ["X"]}
    with pytest.raises(MechanismError, match=(
            r"takes `A\{activity:on\}`, which row 'x' makes: write that row a step of it, "
            r"`A\{activity:off\} -> B`, or bind it apart")):
        built("obj_from")


def test_what_a_row_makes_for_a_folded_row_to_take_stays_in_the_model():
    """SOS makes the RAS{gtpbound:on} row b takes, no state of the RAS{gtpbound:on, !RAF} b makes
    and the binding folds away that b turns."""
    built, definitions = _folded(
        ("b: RAS{gtpbound:on} binds RAF", "p: RAF{!RAS} phosphorylates MEK at S218"),
        "k*members_0_0", apart=[(row, "indra_default") for row in (
            "g: SOS is a GEF for RAS", "h: NF1 is a GAP for RAS")])
    assert _kinds(_end(_build(built, *definitions))) == {"activated_by": ["RAS"]}


def test_two_partners_whose_names_share_a_site_are_refused_together():
    """Names differing only by case give one binding site."""
    with pytest.raises(MechanismError, match=r"S is asked bound to RAF and Raf at once"):
        _build([("z: S{!RAF, !Raf} -> P", "mass_action")])


@pytest.mark.parametrize("rows, law, implied", [
    # Every row a step, its catalyst left to the constant; or read.
    (("a: E + S -> ES", "b: ES -> E + P"), "k", {}),
    (("a: E + S -> ES", "r: ES -> E + S", "b: ES -> E + P"), "k", {}),
    (("a: RAF phosphorylates MEK at S218", "z: MEK{pS218} -> X"), "k", {}),
    (("a: RAF phosphorylates MEK at S218", "z: MEK{pS218} -> X"), "k*enz",
     {"activated_by": ["RAF"]}),
    # Driven by what is read, through the rows between: an input is one of a row's own...
    (("a: RAF phosphorylates MEK at S218", "b: MEK{pS218} phosphorylates ERK at T185",
      "e: ERK{pT185} phosphorylates T at Y5"), "k*enz_0", {"activated_by": ["RAF"]}),
    (("a: X increases K", "b: K + S -> KS", "z: KS -> K + P"), "k*subj",
     {"activated_by": ["X"]}),
    (("x: K phosphorylates S at S1", "a: CYC + S{pS1} -> C", "p: C phosphorylates M at S2"),
     "k*enz_0", {"activated_by": ["K"]}),
    (("x: K activates A", "y: A inhibits E", "r: A{activity:on} -> B by E"), "k*subj_0",
     {"modulated_by": ["K"]}),
    (("x: K activates A", "y: A inhibits E", "r: A -> B by E"), "k/(1+subj_0)",
     {"inhibited_by": ["K"]}),
    (("c: S -> SP by K", "r: SP -> S by PP", "x: S inhibits Q", "z: SP -> R by Q"),
     "k/(1+subj_1)", {"inhibited_by": ["PP"]}),
    (("a: S{~X} moves from cytoplasm to nucleus", "b: X binds S",
      "c: K phosphorylates S{@cytoplasm} at S1"), "k*members_0_1", {"activated_by": ["X"]}),
    # ...any one, what goes round its rows among them.
    (("a: E + S -> ES", "d: ES -> E + P", "p: P phosphorylates M at S2"), "k*obj_from_1_0",
     {"activated_by": ["S"]}),
    (("a: HK{-pH1} + ATP -> HK{pH1} + ADP", "b: HK{pH1} + RR{-pD1} -> HK{-pH1} + RR{pD1}",
      "p: RR{pD1} phosphorylates S at S1"), "k*obj_from_0_0", {"activated_by": ["HK"]}),
    (("a: HK{-pH1} + ATP -> HK{pH1} + ADP", "b: HK{pH1} + RR{-pD1} -> HK{-pH1} + RR{pD1}",
      "p: RR{pD1} phosphorylates S at S1"), "k*obj_from_1_0", {"activated_by": ["ATP"]}),
    # A loop whose net is the reaction's own is another way through it, sharing what it takes.
    (("i: ICT + NADP -> AKG + NADPH by IDH2", "n: NADPH + NAD -> NADP + NADH by NNT",
      "z: ICT + NAD -> AKG + NADH by IDH3"), "k*subj_0*subj_1", {"activated_by": ["IDH2", "NNT"]}),
    (("a: A{-pS1} + ATP -> A{pS1} + ADP by E", "b: C + ADP -> A + ATP by G"), "k*(1+subj_0)",
     {"activated_by": ["E"]}),
    (("p: PEP + ADP -> PYR + ATP by PK", "h: GLC + ATP -> G6P + ADP by HK1",
      "k: GLC + ATP -> G6P + ADP by HK2"), "k*subj_0*subj_1", {"activated_by": ["PK", "HK1"]}),
    # What goes back is more than went where the rows it comes by are fed from outside.
    (("i: M -> N by E", "b: N + Z -> M + M", "p: M phosphorylates S at S1"),
     "k*obj_from_1_1*subj_0", {"modulated_by": ["E"], "activated_by": ["Z"]}),
    (("i: M -> N by E", "b: N + Z -> M + W", "c: W -> M", "p: M phosphorylates S at S1"),
     "k*obj_from_1_1*subj_0", {"modulated_by": ["E"], "activated_by": ["Z"]}),
    (("i: M -> N by E", "b: N + Z -> M + W", "p: M phosphorylates S at S1"),
     "k*obj_from_1_1/(1+subj_0)", {"inhibited_by": ["E"], "activated_by": ["Z"]}),
])
def test_every_row_is_a_step_or_driven_by_what_the_rate_reads(rows, law, implied):
    built, definitions = _folded(rows, law)
    assert _kinds(_end(_build(built, *definitions))) == implied


@pytest.mark.parametrize("rows, law, match", [
    (("a: RAF phosphorylates MEK at S218", "b: MEK{pS218} phosphorylates ERK at T185",
      "e: ERK{pT185} phosphorylates T at Y5"), "k", r"row 'a' .*RAF, an input of it, is read"),
    (("x: X activates E", "e: E phosphorylates T at Y5"), "k",
     "X, an input of it, is read nowhere"),
    (("a: X increases K", "b: K + S -> KS", "z: KS -> K + P"), "k",
     "X, an input of it, is read nowhere"),
    # A kinase beside its phosphatase: each read, in one row or two.
    *[((*k, *p, "e: S{pS1} phosphorylates T at Y5"), law, match)
      for k, p, laws in [
          (("a: K phosphorylates S at S1",), ("d: P dephosphorylates S at S1",),
           ("k", "k*enz_0", "k/(1+enz_1)")),
          (_GK[:2], _GK[2:4], ("k", "k*obj_from_0_0", "k/(1+obj_from_0_2)"))]
      for law, match in zip(laws, (f"{x}, an input of it, is read nowhere" for x in "KPK"))],
    # Another site's kinase drives what it makes, not what it carries on.
    (("b: X binds K", "p: K{!X} phosphorylates M at S1", "q: K phosphorylates M at S5",
      "r: M{pS1, pS5} phosphorylates A at S2"), "k*members_0_0", r"row 'q' .*K, an input of it"),
    # A competitor of what goes round the reaction, by what it takes beside.
    (("a: E + S -> ES", "c: E + S2 -> ES2", "b: ES -> E + P"), "k*obj_from_0_0",
     "S2, an input of it, is read nowhere"),
])
def test_a_row_nothing_read_drives_is_refused(rows, law, match):
    built, definitions = _folded(rows, law)
    with pytest.raises(MechanismError, match=match):
        _build(built, *definitions)


@pytest.mark.parametrize("rows, law, implied", [
    (("a: F activates C", "p: C{activity:on} -> B"), "k*subj_0", {"activated_by": ["F"]}),
    (("a: F inhibits C", "p: C{activity:on} -> B"), "k/(1+subj_0)", {"inhibited_by": ["F"]}),
    (("x: X activates E", "a: E{activity:on} + S -> ES", "b: ES -> E{activity:on} + P"),
     "k*subj", {"activated_by": ["X"]}),
    (("g: TSC2 is a GAP for RHEB", "r: RHEB{gtpbound:on} activates MTOR"), "k/(1+gap/K)",
     {"inhibited_by": ["TSC2"]}),
    (("x: X inhibits M as kinase", "k: K phosphorylates M{kinase:on} at S1",
      "p: M{pS1} phosphorylates E at S1"), "k*enz_1/(1+subj_0)",
     {"inhibited_by": ["X"], "activated_by": ["K"]}),
    # What a bond needs is what the molecule bound is in.
    (("a: AKT phosphorylates BAD at S136", "b: BCLXL binds BAD{-pS136}",
      "z: PKA phosphorylates BAD{!BCLXL} at S155"), "k/(1+enz_0)",
     {"inhibited_by": ["AKT"]}),
    (("a: PKA phosphorylates RAF at S259", "b: RAS binds RAF{-pS259}",
      "z: RAF{!RAS} phosphorylates MEK at S218"), "k*members_0_1/(1+enz_0)",
     {"inhibited_by": ["PKA"], "activated_by": ["RAS"]}),
    # An enzyme making more of itself is read active too.
    (("a: XIAP inhibits CASP3", "c: PROCASP3 -> CASP3 by CASP3", "d: PROCASP3 is degraded"),
     "k*(1+subj_0)", {"activated_by": ["XIAP"]}),
])
def test_a_row_takes_a_molecule_only_as_it_writes_it(rows, law, implied):
    """An enzyme acts in the form the other rows turn it to; what a row takes is as written."""
    built, definitions = _folded(rows, law)
    end = _end(_build(built, *definitions))
    assert _kinds(end).items() >= implied.items() and end.derived == {}


@pytest.mark.parametrize("rows, law", [
    (("a: F inhibits C", "p: C -> B"), "k/(1+subj_0)"),
    (("a: F activates C", "p: C -> B"), "k*subj_0"),
    (("a: RAF phosphorylates MEK at S218", "b: MEK -> X"), "k*enz"),
    (("a: K1 phosphorylates S at S1", "b: K2 phosphorylates S at S2"), "k*enz_0"),
    (("x: X activates E", "a: E + S -> ES", "b: ES -> E + P"), "k*subj"),
])
def test_a_row_changing_what_another_takes_in_any_state_is_refused(rows, law):
    built, definitions = _folded(rows, law)
    with pytest.raises(MechanismError, match=(
            rf"no path leads from \['{rows[0][0]}'\] .* one form, every state of it")):
        _build(built, *definitions)


@pytest.mark.parametrize("rows, law, reaction, implied", [
    # What a row leaves unwritten the scheme writes, so its reaction is the one meant.
    (("a: E + S -> ES", "d: ES -> E + S{pS1}"), "k*obj_from_0_0", "S -> S{pS1}",
     {"activated_by": ["E"]}),
    (("q: A -> X by P", "p: X -> A{pS1} by K"), "k*subj_0", "A -> A{pS1}",
     {"activated_by": ["P"]}),
    (("c: Q -> S", "a: E + S -> ES", "d: ES -> E + S{pS1}"), "k", "Q -> S{pS1}", {}),
    (("k: K phosphorylates S at S1", "j: J phosphorylates S{pS1} at S2",
      "q: PP dephosphorylates S{pS2} at S1"), "k*enz_1", "S -> S{pS2}", {"activated_by": ["J"]}),
    (("a: R binds L", "b: K phosphorylates R{!L} at Y1", "z: R{!L, pY1} -> R{pY1} + L"), "k*enz",
     "R -> R{pY1}", {"activated_by": ["K"]}),
    (("x: X activates MEK", "p: ERK + ATP -> ERK{pT185} + ADP by MEK{activity:on}"), "k*subj_0",
     None, {"activated_by": ["X"]}),
    (("r1: C -> D{pS2}", "r2: K phosphorylates D at S1"), "k*enz", "C -> D{pS2, pS1}",
     {"activated_by": ["K"]}),
    (("a: E + ATP -> EA", "b: EA + S -> EAS", "c: EAS -> E + ADP + S{pS1}"), "k",
     "ATP + S -> ADP + S{pS1}", {}),
    (("d: ESA -> E + S{pS1} + ADP", "a: E + S + ATP -> ESA"), "k", "ATP + S -> ADP + S{pS1}", {}),
    (("a: HK autophosphorylates at H1", "b: HK{pH1} + RR -> HK{-pH1} + RR{pD1}"), "k*enz",
     "RR -> RR{pD1}", {"activated_by": ["HK"]}),
    (("a: E + S -> ES", "d: ES -> E{pS9} + P"), "k", "E + S -> E{pS9} + P", {}),
    (("a: AST + ASP -> AST{activity:on} + OAA",
      "b: AST{activity:on} + AKG -> AST{activity:off} + GLU"), "k*obj_from_0_0",
     "AKG + ASP -> GLU + OAA", {"activated_by": ["AST"]}),
    (("a: R binds R", "b: K0 phosphorylates R at S1", "c: K1 phosphorylates R at S2",
      "d: K2 phosphorylates R at S3", "z: R{!R, pS1, pS2, pS3} -> P"), "k", "R + R -> P", {}),
    # Rows whose own net is the reaction's are another way through it.
    (("r: ADP -> ATP", "b: S + ATP -> S{pS1} + ADP", "z: K phosphorylates S at S1"),
     "k*(enz+obj_from_1_1)", None, {"activated_by": ["ATP", "K"]}),
    # What another row turns back, or takes away, drives the reaction beside it.
    (("a: ATP + GLC -> ADP{~AMPK} + G6P by HK", "b: ADP{~AMPK} + PEP -> ATP + PYR by PKM",
      "c: AMPK + ADP -> AMPK{!ADP}"), "k*subj_0/(1+subj_1/K)", None,
     {"activated_by": ["HK"], "inhibited_by": ["PKM"]}),
    (("b: A binds B binds C", "p: K phosphorylates A{!B, !C} at S1"), "k*members_1_0*members_2_0",
     None, {"activated_by": ["B", "C"]}),
    # A site its scheme does not write is none of what the reaction takes or makes.
    (("a: K1 phosphorylates S at S1", "x: S{pS1} activates K2", "z: K2 phosphorylates S at S2"),
     "k*enz_0", None, {"activated_by": ["K1"]}),
])
def test_a_scheme_is_its_rows_reactions_added_up(rows, law, reaction, implied):
    built, definitions = _folded(rows, law)
    end = _end(_build(built, *definitions))
    assert (reaction and said(end), _kinds(end)) == (reaction, implied)


_TWO_MARKS = ("a: K phosphorylates B at S1", "z: J phosphorylates B at S2")
_AB, _XY = ("a: A -> B by J", "z: B -> C by K"), ("a: X -> Y", "z: S -> P")


@pytest.mark.parametrize("rows, stype, scheme, verdict", [
    (_AB, "Conversion", "obj_from_0() >> obj_to_1() @ k*amount(subj_0)*amount(subj_1)",
     {"activated_by": ["J", "K"]}),
    (_AB, "Conversion", "obj_from_1() >> obj_to_1() @ k*amount(subj_0)*amount(subj_1)",
     "takes `B`, which row 'a' makes"),
    # Of two marks on two sites, one step of both is their sum; one of S2 alone leaves K's out.
    (_TWO_MARKS, "Phosphorylation",
     "sub_1(mod_0='off', mod_1='off') >> sub_1(mod_0='on', mod_1='on') @ k", {}),
    (_TWO_MARKS, "Phosphorylation", "sub_1(mod_1='off') >> sub_1(mod_1='on') @ k*amount(enz_0)",
     r"no path leads from \['a'\]"),
    # A site the scheme leaves out is none of what it takes, so K may feed back through it.
    (("a: K phosphorylates S at S5", "x: S{pS5} inhibits J", "z: J phosphorylates S at S1"),
     "Phosphorylation",
     "sub(mod_2='off') >> sub(mod_2='on') @ k*amount(enz_2)/(1 + amount(enz_0))",
     {"inhibited_by": ["K"], "activated_by": ["J"]}),
    (_XY, "Conversion", "obj_from_0() + obj_from_1() >> obj_to_0() + obj_to_1() @ k",
     "is two its rows run apart: write one of `X -> Y` and `S -> P`"),
    # K1 takes the S the reaction needs. S{pS2, -pT3}, which it would turn into the product, is
    # nowhere: no row makes it, and S starts in neither state.
    *[(("a: K1 phosphorylates S at T3", f"d: {s} + ATP -> S{{pT3, pS2}} + ADP by K5"),
       "Conversion", "obj_from_0_1(S2='u') + obj_from_1_1() >> obj_to_0_1() + obj_to_1_1() @ "
       "k/(1 + amount(enz))", {"inhibited_by": ["K1"]}) for s in ("S{-pT3}", "S{-pT3, -pS2}")],
    # A second source of what the last row takes, whatever that row makes of it.
    *[((source, "a: A -> C", "b: C is degraded"), "DecreaseAmount",
       f"{a}() >> None @ k*(1 + amount(subj))", "by row 'j', its rows do another way")
      for source, a in (("j: J increases C", "obj_from"), ("j: D -> C by J", "obj_from_1"))],
])
def test_a_scheme_is_checked_against_the_sum_of_its_rows(rows, stype, scheme, verdict):
    def build():
        return _build([(rows, "fold")], _scheme(stype, scheme, "k", policy="fold"))
    if isinstance(verdict, dict):
        assert _kinds(_end(build())) == verdict
        return
    with pytest.raises(MechanismError, match=verdict):
        build()


def test_a_reaction_makes_no_partner_of_a_binding_it_leaves_out():
    """Round forty-six: L, let go of the R{!L} that a row binding it makes, comes of nothing where
    that row only drives the reaction."""
    rows = ("b: L binds R", "z: R{!L} + S -> R{~L} + L + P")
    scheme = "obj_from_1_1() >> {}obj_to_2_1() @ k*(1+amount(members_0_0))"
    assert _kinds(_end(_build([(rows, "fold")], _scheme(
        "Conversion", scheme.format(""), "k", policy="fold")))) == {"activated_by": ["L"]}
    with pytest.raises(MechanismError, match="the nearest they come is `S -> P`"):
        _build([(rows, "fold")], _scheme(
            "Conversion", scheme.format("obj_to_1_1() + "), "k", policy="fold"))


def _network(over, rows, step=-1):
    """The network of ``over``, its reaction row ``step``'s."""
    taken, made = taken_and_made(over[step])
    return influence.network(over, rows, Composed(taken, made),
                             frozenset({range(len(over))[step]}))


@pytest.mark.parametrize("partner", ["Q", "Zq"])
def test_a_complex_the_joint_rule_makes_is_read_apart_whatever_its_partner_is_called(partner):
    """Round forty-two: what a chain ending in a binding folds away is told by forms, not names."""
    _build([(("b: C -> S", f"z: S binds {partner}"), "fold"),
            ((f"y: S{{!{partner}}} phosphorylates M at S1",), "indra_default")],
           _rate_of("Complex", "k", "k"))


def test_a_way_through_starts_from_a_seeded_mutant():
    """Round thirty-nine: a mutant the model seeds is a form it starts in."""
    rows, definitions = _folded((
        "a: K1 phosphorylates S{mut:V600E} at S1", "d: PP dephosphorylates S{mut:V600E} at S1",
        "p: S{mut:V600E, pS1} -> P by K2"), "k*enz_0/(1+enz_1/K)")
    end = _end(_build(rows, *definitions, seeds=[
        ("S", Agent("S", mutations=[MutCondition("600", "V", "E")]), 1.0)]))
    assert (end.steps, _kinds(end)) == (
        ("a", "p"), {"activated_by": ["K1"], "inhibited_by": ["PP"]})


def test_signs_are_kept_per_statement_not_per_grounding():
    """round twenty-four: two rows alike but for a name (sharing a grounding), or for the side of a
    conversion a molecule is on, are signed apart."""
    def over(*rows, grounded=()):
        stmts = stmts_from_json([with_defaults(_row(r)["statement"]) for r in rows])
        for agent in (a for s in stmts for a in s.real_agent_list() if a.name in grounded):
            agent.db_refs = {"HGNC": "19383"}
        return tuple(stmts)

    influence._known.clear()
    for target, sign in (("S", -1), ("S_oe", None), ("S", -1)):
        net = _network(over(f"x: T inhibits {target}", "p: S phosphorylates T at Y1",
                            grounded=("S", "S_oe")), ["x", "p"])
        assert (0 in net.leads, net.sign(Agent("T"), {0})) == (sign is not None, sign)
    for conversion, sign in (("r1: M3 -> M1 + M2 by E", 1), ("r1: M2 + M3 -> M1 by E", -1),
                             ("r1: M3 -> M1 + M2 by E", 1)):
        net = _network(over(conversion, "p: K phosphorylates M2 at S1"), ["r1", "p"])
        assert net.sign(Agent("E")) == sign


@pytest.mark.parametrize("sites, kinds", [(4, "activated_by"), (7, "modulated_by")])
def test_a_chain_of_too_many_forms_is_unsigned_not_refused(sites, kinds):
    at = range(1, sites + 1)
    rows, definitions = _folded((
        *(f"b{i}: K{i} phosphorylates S at S{i}" for i in at),
        f"z: S{{{', '.join(f'pS{i}' for i in at)}}} phosphorylates T at Y1"),
        "*".join(["k", *(f"enz_{i - 1}" for i in at)]))
    end = _end(_build(rows, *definitions))
    assert _kinds(end) == {kinds: [f"K{i}" for i in at]}
    assert end.unfollowed == (kinds == "modulated_by")


def test_a_dimer_forms_alike_whatever_its_halves_carry():
    """Two receptors that differ meet either way round, and a ligand on either half of a dimer is
    one of its two ways on: else EGF, turning EGFR{pY1068} over, would lower what it raises."""
    over = tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in (
        "l: EGF binds EGFR", "d: EGFR{!EGF} binds EGFR{!EGF}",
        "t: EGFR{!EGFR} autophosphorylates at Y1068",
        "z: EGFR{pY1068} phosphorylates SHC at Y317")]))
    net = _network(over, ["l", "d", "t", "z"])
    assert net.sign(over[0].members[0]) == 1
    of = {tuple(sorted(r["reactants"])): 0.0 for r in net.model.reactions}
    for r, scale, row in zip(net.model.reactions, net.scale, net.row):
        if row == 1 and len(r["reactants"]) == 2:
            of[tuple(sorted(r["reactants"]))] += scale
    assert {len(set(xs)): times for xs, times in of.items() if times} == {1: 1.0, 2: 2.0}


def test_what_lowers_the_product_does_so_where_it_stays():
    """Taken away as it is made, the A{pS1} that makes more A would leave P, its kinase, lowering
    it."""
    over = tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in (
        "a: A increases A", "d: P phosphorylates A at S1")]))
    assert _network(over, ["a", "d"]).sign(over[1].enz) == 1


def test_a_by_product_other_rows_make_tells_nothing_of_the_reaction():
    """NADH turns C over without ATP, sparing it for A's kinase, though less ADP is made."""
    over = tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in (
        "a: C + ATP -> B + ADP by G", "b: C + NADH -> B + NAD by G",
        "c: A{-pS1} + ATP -> A{pS1} + ADP by F")]))
    assert _network(over, ["a", "b", "c"]).sign(over[1].obj_from[1]) == 1


def _row_signs(over, rows):
    """The signs each row but the last drives the last's reaction with."""
    net = _network(over, rows)
    return [set(influence._joined(net._trails(j, turn) for turn in np.eye(len(net.net))[
        (net.row == j) & net.on & net.live])[1] or ()) for j in range(len(over) - 1)]


def test_a_degradation_takes_its_complex_apart_and_feeds_nothing():
    """round twenty-eight: `K{!X} is degraded` drains the X{!K} the last row acts as, letting X
    go; taking A away, `D decreases A` competes with `A -> K` but feeds it nothing."""
    def over(*rows):
        return tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in rows]))

    influence._known.clear()
    rows = ("b: X binds K", "d: K{!X} is degraded", "p: X{!K} phosphorylates S at S1")
    assert _row_signs(over(*rows), ["b", "d", "p"])[1] == {-1}
    rows = ("d: D decreases A", "c: A -> K", "r: K phosphorylates E at S1")
    assert _row_signs(over(*rows), ["d", "c", "r"]) == [{-1}, {1}]
    net = influence.reactions(over(*rows))
    assert [net.fed(Agent(x), k) for k, x in enumerate("AAK")] == [set(), set(), {1}]


_E9, _J10 = "e: E phosphorylates K at S9", "j: J phosphorylates K{pS9} at S10"


@pytest.mark.parametrize("rows, signs", [
    # What drains the K a path brought takes back no more than it brought.
    (("a: A -> K by E", "j: J phosphorylates K at S9", "d: D decreases K{pS9}", "p: K"),
     [{1}, {-1}, {-1}]),
    # A mark that leads to a loss lowers what acts in any state (GSK3B's on MYC, before FBXW7's).
    ((_E9, "j: J phosphorylates K{pS9} at S10", "d: D decreases K{pS10}", "p: K"),
     [{-1}, {-1}, {-1}]),
    ((_E9, "b: K{pS9} binds L", "d: D decreases K{!L}", "p: K"), [{-1}, {-1}, {-1}]),
    ((_E9, "m: K{pS9} moves from cytoplasm to nucleus", "d: D decreases K{@nucleus}",
      "p: K{@cytoplasm}"), [{-1}, {-1}, set()]),
    # ... nor gives back the K{-pS9} E used up, by a loss of K that J's K{pS9} escapes.
    ((_E9, _J10, "d: D decreases K{-pS10}", "p: K{-pS9}"), [{-1}, set(), {-1}]),
    (("a: A -> K by E", "j: J phosphorylates K at S9", "m: K moves from cytoplasm to nucleus",
      "d: D decreases K{pS9, @nucleus}", "p: K{@cytoplasm}"), [{1}, set(), {-1}, set()]),
    # A, given back as it starts, the state J took it in, is put back (round forty-one).
    (("j: J phosphorylates A at S1", "a: A{pS1} -> B by U", "b: B -> A by V", "p: A{-pS1}"),
     [{-1}, {1}, {1}]),
    (("a: E + S{pS1} -> ES", "b: ES -> E + S", "p: S{-pS1}"), [{1}, {1}]),
    # Of three binding each other, one bound to the second is kept from the third.
    (("a: X -> Z by E", "b: X binds L binds Y", "p: X{~L}"), [{-1}, {-1}]),
    (("a: E decreases Y", "b: X binds L binds Y", "p: Y{~X}"), [{-1}, {-1}]),
])
def test_a_path_gives_back_nothing_it_took_and_takes_nothing_it_gave(rows, signs):
    """round thirty."""
    over = tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in (
        *rows[:-1], f"{rows[-1]} phosphorylates Q at S2")]))
    influence._known.clear()
    assert _row_signs(over, [r.partition(":")[0] for r in rows]) == signs


def test_a_chain_reads_its_rows_in_any_order_but_the_last():
    """A row reads a molecule as it writes it, but what acts, active where a control row turns its
    activity, wherever the rows are written: MYC, WEE1's CDK1, AKT's RAF in any state."""
    def chained(*rows):
        return influence._chained(tuple(stmts_from_json(
            [with_defaults(_row(r)["statement"]) for r in rows])))

    for rows, last, active in [
            (("a: AKT phosphorylates FOXO at T24", "m: FOXO{-pT24} moves from cytoplasm to nucleus"),
             "t: FOXO{@nucleus} increases G", False),
            (("a: GSK3B phosphorylates MYC at T58", "d: MYC{pT58} is degraded"),
             "t: MYC increases G", False),
            (("w: WEE1 phosphorylates CDK1 at Y15", "c: CDC25 dephosphorylates CDK1 at Y15"),
             "t: CDK1 phosphorylates RB at S807", False),
            (("e: EGF activates EGFR", "d: CBL decreases EGFR{activity:on}"),
             "t: EGFR phosphorylates GAB1 at Y627", True),
            (("a: AKT phosphorylates RAF at S259", "b: YWHAB inhibits RAF{pS259}"),
             "t: RAF phosphorylates MEK at S218", True),
            (("s: SOS1 is a GEF for RAS", "n: NF1 is a GAP for RAS"),
             "t: RAS activates RAF", True)]:
        for order in (rows, rows[::-1]):
            acts = constraints._subject(chained(*order, last)[-1])
            assert acts.mods == []
            assert (acts.activity is not None and acts.activity.is_active) == active
    # What is acted on, and what a row turns itself, stay as written.
    taken = chained("f: F inhibits C", "p: C -> B")
    assert taken[1].obj_from[0].activity is None
    loop = chained("x: ERK activates RSK", "y: RSK activates ERK", "z: ERK phosphorylates S at S1")
    assert [constraints._subject(s).activity is not None for s in loop] == [True, True, True]


def test_a_chain_needs_its_steps_formed():
    """round twenty-five: a step folded away needs what it takes formed or seeded."""
    def statements(*rows):
        return [_row(r)["statement"] for r in rows]

    step = statements("k: K phosphorylates M{pS5} at S1", "p: M{pS1} phosphorylates E at S1")
    with pytest.raises(MechanismError, match=r"reads `amount\(M\(S5='p'\)\)`, but nothing"):
        _chain(step, "k*enz_0*sub_0")
    seeded = Agent("M", mods=[ModCondition("phosphorylation", "S", "5")])
    assert _end(_chain(step, "k*enz_0*sub_0", seeds=[("M", seeded, 1.0)])).joint == ("r1", "r2")


def test_a_chain_takes_its_seeds_as_its_rows_need_them():
    """round twenty-six: a mutant need takes the mutant; two docking sites of one pair are two
    rules. Round twenty-seven: a bound need takes its complex from either side; a loop takes a seed
    to start it."""
    def statements(*rows):
        return [_row(r)["statement"] for r in rows]

    mutant = statements("k: K phosphorylates M{mut:V600E} at S1",
                        "p: M{mut:V600E, pS1} phosphorylates T at Y1")
    with pytest.raises(MechanismError, match=r"reads `amount\(M\(V600='E'\)\)`, but nothing"):
        _chain(mutant, "k*enz_0*sub_0", seeds=[("M", Agent("M"), 1.0)])
    v600e = Agent("M", mutations=[MutCondition("600", "V", "E")])
    assert _end(_chain(mutant, "k*enz_0*sub_0", seeds=[("M", v600e, 1.0)])).joint == ("r1", "r2")
    docked = statements("a: GRB2 binds EGFR{pY1068}", "b: GRB2 binds EGFR{pY1173}",
                        "p: GRB2{!EGFR} phosphorylates SOS at S1")
    sites = [(f"E{y}", Agent("EGFR", mods=[ModCondition("phosphorylation", "Y", y)]), 1.0)
             for y in ("1068", "1173")]
    assert _end(_chain(docked, "k*(members_1_0 + members_1_1)", seeds=sites)).joint == (
        "r1", "r2", "r3")
    # round twenty-seven: a bound need seeded from either side; a loop started by a seed; the
    # mutant a folded catalyst is made from read, not wild type.
    bound = statements("k: K phosphorylates M{!X} at S1", "p: M{pS1} phosphorylates A at S1")
    for one, other in (("M", "X"), ("X", "M")):
        seed = Agent(one, bound_conditions=[BoundCondition(Agent(other))])
        assert _end(_chain(bound, "k*enz_0*sub_0", seeds=[("MX", seed, 1.0)])).joint == ("r1", "r2")
    loop = statements("b: Y{pS1} phosphorylates X at S1", "a: X{pS1} phosphorylates Y at S1",
                      "c: Y{pS1} phosphorylates Z at S1", "p: Z{pS1} phosphorylates T at S1")
    started = Agent("Y", mods=[ModCondition("phosphorylation", "S", "1")])
    assert _kinds(_end(_chain(loop, "k*sub_0*sub_1", seeds=[("Y", started, 1.0)]))) == {
        "activated_by": ["X", "Y"]}
    read = statements("k: K phosphorylates M{mut:V600E} at S1", "p: M{pS1} phosphorylates E at S1")
    text = _chain(read, "k*enz_0*sub_0", seeds=[("M", v600e, 1.0), ("W", Agent("M"), 1.0)],
                  text=True)
    wild = re.search(r"(\w+) is \"M\(V600='WT'", text).group(1)
    assert wild not in next(line for line in text.splitlines() if "_rate :=" in line)


_ES = ("a: E + S -> ES", "c: ES -> E + P")
_MARKS = ("k: K phosphorylates S at S1", "j: J phosphorylates S at S2")
_BOTH = "sub_0(mod_0='off', mod_1='off') >> sub_0(mod_0='on', mod_1='on') @ k*"
_TNF = ("a: TNF binds TNFR", "b: TNFR{!TNF} binds TRADD", "c: TRADD{!TNFR} binds RIPK",
        "d: RIPK{!TRADD} phosphorylates IKK at S1")
_IKK = "sub(mod_3='off') >> sub(mod_3='on') @ k*amount(members_1_1)"
_SP = ("a: S -> SP by K", "b: SP -> S by PP", "c: SP -> P")
_K_AT_PT5 = "k: K phosphorylates S{pT5} at S1"


@pytest.mark.parametrize("rows, scheme, apart, seeds, verdict", [
    # What the rule gives back is read by its amount, whatever role writes it on either side.
    (_ES, "obj_from_0_0() + S() >> obj_to_0_1() + P() @ k", [], [], {"activated_by": ["E"]}),
    (("m: M activates A", "c: A{activity:on} becomes B"),
     "subj() + obj() >> subj_0() + target() @ k", [], [], {"activated_by": ["M"]}),
    # A partner the rule lets go drives it, though the reaction only frees it.
    (("b: EGF binds EGFR", "d: EGFR{!EGF} is degraded"),
     "members_1_0() >> None @ k*amount(members_0_0) delete_molecules", [], [],
     {"activated_by": ["EGF"]}),
    # A molecule's name is it in the states every row naming it writes, in whichever order.
    *[(rows, f"A(S1='u') >> B() @ k*amount(subj_{x})*amount(enz_{y})", [], [],
       {"activated_by": [["X", "Y"][x], ["X", "Y"][y]]}) for x, y, rows in (
        (0, 1, ("x: X activates A", "y: Y phosphorylates A{activity:on} at S1", "c: A{pS1} -> B")),
        (1, 0, ("y: Y phosphorylates A{activity:on} at S1", "x: X activates A", "c: A{pS1} -> B")),
    )],
    # Of a product something else binds, only what the chain's rows bind counts.
    *[(("a: A -> B", "b: B -> C"), "A() >> C() @ k", [o], [], {})
      for o in ("o: C binds Z", "o: C binds A")],
    # A row that only binds may drive the reaction, however it is written.
    *[((b, "t: EGFR{!EGF} autophosphorylates at Y1068"),
       f"{r}_1_0(Y1068='u') >> {r}_1_0(Y1068='p') @ k*amount({r}_0_0)", [], [],
       {"activated_by": ["EGF"]}) for b, r in (("b: EGF binds EGFR", "members"),
                                               ("b: EGF + EGFR -> EGFR{!EGF}", "obj_from"))],
    # A step's enzyme is an activator though no row reads its mark.
    (_MARKS, _BOTH + "amount(enz_0)", [], [], {"activated_by": ["K"]}),
    (_MARKS, _BOTH + "amount(enz_0)*amount(enz_1)", [], [], {"activated_by": ["K", "J"]}),
    # A row letting go hands nothing on, so TNF is read too.
    (_TNF, _IKK + "*amount(members_0_0)", [], [], {"activated_by": ["TNF", "TRADD"]}),
    (_TNF, _IKK, [], [], "TNF, an input of it, is read nowhere"),
    # Nor does one a partner it lets go, so what binds it is read.
    *[(rows, scheme.format("*amount(members_1_0)"), [], [], f"{x}, an input of it, is read nowhere")
      for x, rows, scheme in (
        ("IKB", ("a: IKB binds NFKB", "b: NFKB{!IKB} is degraded",
                 "c: NFKB{~IKB} increases TNF"), "None >> obj_2() @ k{}"),
        ("L", ("a: L binds R", "b: R{!L} is degraded", "c: R phosphorylates S at S1"),
         "sub(mod_2='off') >> sub(mod_2='on') @ k{}"))],
    # A scheme that splits into parts of its rows', each of them a reaction.
    (("a: E + S1 -> ES1", "b: ES1 -> E + P1", "c: E + S2 -> ES2", "d: ES2 -> E + P2"),
     "S1() + S2() >> P1() + P2() @ k", [], [],
     r"two its rows run apart: write one of `S1 -> P1` and `S2 -> P2`"),
    (("q: Q increases S", "d: S is degraded", "k: K phosphorylates S at S1"),
     "S(S1='p') >> S(S1='u') @ k", [], [], r"two its rows run apart: write one of "),
    # SP, there as S is, is taken as PIP2 is beside PI3K and PTEN; S{pS1}, which K makes, is not.
    *[(_SP, f"{s}() >> P() @ k*amount(subj_0)/(1+amount(subj_1))", [], [],
       {"activated_by": ["K"], "inhibited_by": ["PP"]}) for s in ("SP", "S")],
    (("a: K phosphorylates S at S1", "b: PP dephosphorylates S at S1", "c: S{pS1} -> P"),
     "S(S1='p') >> P() @ k*amount(enz_0)/(1+amount(enz_1))", [], [],
     r"takes `S\{pS1\}`, which its row 'a' makes, folded away"),
    # A scheme may leave out the state K's row beside it turns, whatever else makes S{pS1}.
    *[(("k: K phosphorylates S at S1", "z: S{-pS1} -> P"), f"{s}() >> P() @ k/(1+amount(enz))",
       apart, [], {"inhibited_by": ["K"]}) for s in ("obj_from", "S")
      for apart in ([], ["o: K phosphorylates S at S1"])],
    # A state its rows take a molecule in, and none of them turns, is written.
    (("a: K phosphorylates S at S1", "b: S{pS1, mut:V600E} -> P"),
     "sub_0(mod_0='off') >> obj_to_1() @ k*amount(enz_0)", [], ["S{mut:V600E}", "S"],
     r"also turns `S -> P`, .* the states they take, `S\{-pS1, mut:V600E\}`"),
    # A rate may read a form its rows fold away.
    (("k: K phosphorylates S at S1", "q: K phosphorylates S{pS1} at S2"),
     "sub_0(mod_0='off', mod_1='off') >> sub_0(mod_0='on', mod_1='on') @ k*amount(sub_1)", [], [],
     {}),
    # A state no site takes is refused by name, as a one-row scheme's is.
    (("s: SOS is a GEF for RAS", "m: RAS{gtpbound:on} activates RAF"),
     "obj_1(activity='off') >> obj_1(activity='active') @ k*amount(gef)", [], [],
     r"state 'off' RAF's site 'activity' does not take; .*\['inactive', 'active'\]"),
    # What a scheme may write instead is said.
    (("a: A + X -> B", "b: B -> C"), "obj_from_0() + obj_from_1_0() >> obj_to_0_1() @ k", [], [],
     "write its item, then its row's position: `obj_from_0_0` or `obj_from_0_1`"),
])
def test_a_chain_answers_as_round_forty_seven_found_it_should(rows, scheme, apart, seeds, verdict):
    """Round forty-seven."""
    def build():
        return _build([(rows, "fold"), *((row, "indra_default") for row in apart)], _scheme(
            _row(rows[-1])["statement"]["type"], scheme, "k", policy="fold"), seeds=_seeds(*seeds))
    if isinstance(verdict, dict):
        assert _kinds(_end(build())) == verdict
        return
    with pytest.raises((MechanismError, ModelUpdateError), match=verdict):
        build()


@pytest.mark.parametrize("rows, scheme, apart, seeds, wrong", [
    # Made, taken away or seeded elsewhere, a form the binding folds away is no claim of its.
    (_ES, "S() >> P() @ k*amount(obj_from_0_0)", ["n: Y -> ES", "i: ES activates Q"], [], None),
    (_ES, "S() >> P() @ k*amount(obj_from_0_0)", [], ["ES"], None),
    ((_K_AT_PT5, "g: S{pS1} increases G"), "None >> obj_1() @ k*amount(enz)*amount(sub)",
     ["t: T phosphorylates S at T5", "o: J phosphorylates S{-pT5} at S1"], [], None),
    (("d: X decreases M", "p: M phosphorylates E at S1"),
     "sub(mod_1='off') >> sub(mod_1='on') @ k*amount(enz)/(1+amount(subj))",
     ["t: T increases M"], [], None),
    # Needed by a row and formed by nothing, it is told as any such form is: the server starts none.
    (_ES, "S() >> P() @ k*amount(obj_from_0_0)", ["i: ES activates Q"], [],
     r"rows \['i'\] build rules that never fire .* Row 'i' takes what row 'a' makes, folded into "
     r"binding 'a\+c': join it into that binding, or bind 'a' in a binding of its own too"),
    (("a: A -> B", "b: B -> C"), "A() >> C() @ k", ["l: B -> D"], [],
     r"rows \['l'\] build rules that never fire .* Row 'l' takes what row 'a' makes, folded"),
    # Nor is what it does with an enzyme the rate leaves out.
    (("x: D inhibits K", "p: K phosphorylates S at S1"),
     "sub(mod_1='off') >> sub(mod_1='on') @ k/(1+amount(subj))",
     ["w: K phosphorylates W at S1"], [], None),
    (("x: D inhibits K", "p: K phosphorylates S at S1"),
     "sub(mod_1='off') >> sub(mod_1='on') @ k/(1+amount(subj))", ["u: U increases K"], [], None),
])
def test_what_else_the_model_does_with_a_folded_form(rows, scheme, apart, seeds, wrong):
    with nullcontext() if wrong is None else pytest.raises(
            (MechanismError, ModelUpdateError), match=wrong):
        _build([(rows, "fold"), *((row, "indra_default") for row in apart)], _scheme(
            _row(rows[-1])["statement"]["type"], scheme, "k", policy="fold"), seeds=_seeds(*seeds))


_ES_CIS = ("b: E binds S", "c: E{!S} phosphorylates S at T1")
_T1 = "sub(mod_1='off') >> sub(mod_1='on') @ "


@pytest.mark.parametrize("rows, scheme, verdict", [
    # A row's rule turning back an earlier one is told by the rows' order, not BioNetGen's.
    (("l: EGF binds EGFR", "g: EGFR{!EGF} binds GRB2", "s: GRB2{!EGFR} binds SOS1"),
     "EGF(egfr=None) + EGFR(egf=None, grb2=None) + GRB2(egfr=None, sos1=None) + SOS1(grb2=None) "
     ">> EGF(egfr=1) % EGFR(egf=1, grb2=2) % GRB2(egfr=2, sos1=3) % SOS1(grb2=3) @ k", {}),
    (("x: S binds X", "y: S{!X} binds Y", "z: S{!X, !Y} binds Z"),
     "S(x=None, y=None, z=None) + X(s=None) + Y(s=None) + Z(s=None) "
     ">> S(x=1, y=2, z=3) % X(s=1) % Y(s=2) % Z(s=3) @ k", {}),
    # What the reaction takes raises it by mass action: a rate saturating in it is no reversal.
    *[(_ES_CIS, _T1 + rate, {"activated_by": ["E"]}) for rate in (
        "k*amount(members_0_0)/(k + amount(sub))", "k*amount(members_0_0)*amount(sub)/(k + "
        "amount(sub)^2)*amount(sub)", "k*amount(members_0_0)")],
    (_ES_CIS, _T1 + "k*amount(members_0_0)/amount(sub)^2",
     "by row 'b', S raises its reaction, but its net rate falls as S rises: write it"),
    (("i: S inhibits K", "p: K phosphorylates S at S1"),
     _T1 + "k*amount(enz)/(1 + amount(subj))", {"activated_by": ["K"]}),
    (("i: S inhibits K", "p: K phosphorylates S at S1"), _T1 + "k*amount(enz)*(1 + amount(subj))",
     "S lowers its reaction, but its net rate rises as S rises, beside what mass"),
    # Taken by the reaction, it need not be read beside the molecule it binds; else it must.
    (_ES_CIS, _T1 + "k", r"nothing carrying its effect: E, an input of it, is read nowhere"),
    (("b: sorafenib binds RAF", "p: RAF{~sorafenib} phosphorylates MEK at S218"),
     _T1 + "k*amount(members_1_0)", "sorafenib, an input of it, is read nowhere"),
    # What a refusal tells to write.
    (("r: E phosphorylates S at T20", "c: C inhibits E"),
     "sub(mod_0='off') >> sub(mod_0='on') @ k*amount(enz)",
     r"row 'c' folds into its rate .*: C, an input of it, is read nowhere"),
    (("a: A -> B", "b: B -> C", "c: C inhibits E"), "A() >> C() @ k",
     r"no path leads from \['c'\] to what that makes"),
    (("i: ERK{pT185} increases D", "d: D dephosphorylates ERK at T185"),
     "sub(mod_1='on') >> sub(mod_1='off') @ k*amount(enz)*amount(subj)",
     r"takes `ERK\{pT185\}`, which nothing forms: seed it"),
    (("b: EGF binds EGFR", "t: EGFR{!EGF} autophosphorylates at Y1068"),
     "members_1_0(mod_1='off') >> members_1_0(mod_1='on') @ k*amount(members_0_0)",
     r"Autophosphorylation is none: write the site itself \(`Y1068='u'`, `Y1068='p'`\)"),
])
def test_a_chain_answers_as_round_forty_eight_found_it_should(rows, scheme, verdict):
    """Round forty-eight."""
    def build():
        return _build([(rows, "fold")], _scheme(
            _row(rows[-1])["statement"]["type"], scheme, "k", policy="fold"))
    if isinstance(verdict, dict):
        assert _kinds(_end(build())) == verdict
        return
    with pytest.raises((MechanismError, ModelUpdateError), match=verdict):
        build()


@pytest.mark.parametrize("rows, law, expect", [
    (("x: Vemurafenib inhibits BRAF{mut:V600E}", "r: BRAF{mut:V600E} phosphorylates MEK at S218"),
     "k/(1+subj_0)", {"inhibited_by": ["Vemurafenib"]}),
    (("t: M moves from nucleus to cytoplasm", "p: M{@cytoplasm} phosphorylates E at S1"),
     "k*agent_0", {"activated_by": ["M"]}),
    (("k: K phosphorylates M{!X} at S1", "p: M{pS1} phosphorylates A at S1"), "k*enz_0",
     {"activated_by": ["K"]}),
    (("k: K phosphorylates M at S1", "p: P dephosphorylates M{pS5} at S1",
      "r: M{pS1} phosphorylates E at S2"), "k*enz_0/(1+enz_1)",
     {"activated_by": ["K"], "inhibited_by": ["P"]}),
    (("x: X inhibits M{kinase:on}", "p: M phosphorylates E at S1"), "k*enz_1/(1+subj_0/k)",
     {"activated_by": ["M"], "inhibited_by": ["X"]}),
])
def test_a_form_nothing_makes_is_the_models_to_say(rows, law, expect):
    """Round forty-eight: a form a folded row takes, that no row forms and nothing seeds."""
    built, definitions = _folded(rows, law)
    assert _kinds(_end(_build(built, *definitions))) == expect


# The rows of the table below that several of its cases join.
_GPI = ("h: GLC -> G6P by HK", "d: G6P -> PG by G6PD", "i: G6P -> F6P by GPI")
_ABC = ("b: C -> B by PP", "l: A -> B by L", "a: B -> C by K")
_TWO_WAYS = ("l: A -> B by L", "b: B -> A by PP", "c: A -> C by J", "a: B -> C by K")
_SIDE = ("d: D -> C by X", "a: A -> C by Z", "b: C -> B by Y")
_FUTILE = ("p: S + ATP -> SP + ADP by PKA", "f: SP -> S by PP", "c: GLC -> G6P by HK1",
           "l: GLC + ATP -> G6P + ADP by HK2")
_PLC = ("a: PIP2 -> PIP3 by PI3K", "b: PIP3 -> PIP2 by PTEN", "l: PIP2 -> DAG + IP3 by PLC")
_ISO = ("b: J + S -> JS", "t: JS -> J + P", "l: S -> P by K")
_BACK = ("k: K phosphorylates S at S1", "d: S{pS1} -> D by X", "l: PP dephosphorylates S at S1")
_HELD = ("u: S{pS1, !X} -> X{~S} + S{pS1, ~X}", "d: PP dephosphorylates S{~X} at S1",
         "b: X{~S} + S{-pS1, ~X} -> S{-pS1, !X}")
_FREE = ("a: K phosphorylates S at S1", "l: S{pS1, -pT2} -> P by J")
_CBL = ("d: EGFR{ubK1} is degraded", "u: CBL ubiquitinates EGFR at K1")
_CTNNB1 = ("p: PPX dephosphorylates CTNNB1 at S33", "g: GSK3B phosphorylates CTNNB1 at S33",
           "d: DVL inhibits GSK3B", "z: CTNNB1{-pS33} moves from cytoplasm to nucleus")
_IN = "CTNNB1(loc='cytoplasm', S33='u') >> CTNNB1(loc='nucleus', S33='u') @ k*amount(subj)*"
_NEW_B = ("e: G -> B", "r: X inhibits B", "c: B{activity:on} binds P")
_ATP = ("a: ADP + PEP -> ATP + PYR by PKM", "b: FRU + ATP -> F6P + ADP by KHK",
        "c: GLC + ATP -> G6P + ADP by HK")
_ON = "sub_0(mod_0='off', mod_2='off') >> sub_0(mod_0='on', mod_2='on') @ k"
_SECOND = r"by row '%s', its rows do another way, `%s`: one rate is not both"


@pytest.mark.parametrize("rows, scheme, apart, seeds, verdict", [
    # One reaction, in whatever order its steps are joined.
    *[(rows, f"GLC() >> F6P() @ k*amount(subj_{x})*amount(subj_{y})/(1+amount(subj_1))", [], [],
       {"activated_by": kinds, "inhibited_by": ["G6PD"]}) for rows, x, y, kinds in (
        (_GPI, 0, 2, ["HK", "GPI"]), (_GPI[::-1], 2, 0, ["GPI", "HK"]))],
    *[(rows, "A() >> C() @ k*amount(subj_1)*amount(subj_2)/(1+amount(subj_0))", [], [],
       {"inhibited_by": ["PP"], "activated_by": kinds}) for rows, kinds in (
        (_ABC, ["L", "K"]), ((_ABC[0], _ABC[2], _ABC[1]), ["K", "L"]))],
    # One flux through its rows and two ways through them are one reaction.
    *[(rows, f"A() >> C() @ k*(amount(subj_{j}) + amount(subj_{x})*amount(subj_3)"
       f"/(1+amount(subj_{y})))", [], [], {"inhibited_by": ["PP"], "activated_by": kinds})
      for rows, j, x, y, kinds in ((_TWO_WAYS, 2, 0, 1, ["L", "J", "K"]),
                                   ((*_TWO_WAYS[1:], _TWO_WAYS[0]), 1, 2, 0, ["J", "K", "L"]))],
    (("b: EGFR{~EGFR} + EGFR{~EGFR} -> EGFR{!EGFR}",
      "l: EGFR{!EGFR} transphosphorylates at Y1068"),
     "EGFR(egfr=None, Y1068='u') + EGFR(egfr=None) >> EGFR(egfr=1, Y1068='p') % EGFR(egfr=1) @ k",
     [], [], {}),
    # A second source of the product, beside a step or a drain and in any order.
    *[(rows, "A() >> B() @ k*amount(subj_0)*amount(subj_1)*amount(subj_2)", [], [],
       _SECOND % ("d", "D -> B")) for rows in (_SIDE, (_SIDE[0], _SIDE[2], _SIDE[1]))],
    (("q: SUC -> PYR by J", "d: GLC -> SORB by AR", "l: GLC -> PYR by GLY"),
     "GLC() >> PYR() @ k*(amount(subj_0)+amount(subj_2))/(1+amount(subj_1))", [], [],
     _SECOND % ("q", "SUC -> PYR")),
    (("q: Q -> P by J", "b: K + S -> KS", "l: KS -> K + P"),
     "S() >> P() @ k*(amount(subj_0)+amount(obj_from_0_1))", [], [], _SECOND % ("q", "Q -> P")),
    (("j: E -> A by K1", "l: E -> A + A by K2"),
     "E() >> A() + A() @ k*(amount(subj_0)+amount(subj_1))", [], [], _SECOND % ("j", "E -> A")),
    # A cycle spending ATP beside a direct way is no second way spending it.
    *[(rows, f"GLC() + ATP() >> G6P() + ADP() @ k*amount(subj_{len(rows) - 1})", [], [],
       r"by row '[cp]'.*, its rows do another way") for rows in (_FUTILE, (
           *_FUTILE[:2], _FUTILE[3]))],
    # Two isozymes are each a step, written as one row or as a binding and a turnover.
    *[(("c: S -> P by J", "l: S -> P by K"), f"S() >> P() @ {rate}", [], [], kinds)
      for rate, kinds in (("k*amount(subj_0)", {"activated_by": ["J"]}), ("k", {}),
                          ("k*amount(subj_1)", {"activated_by": ["K"]}))],
    (_ISO, "S() >> P() @ k*amount(subj_2)", [], [], {"activated_by": ["K"]}),
    # ...but a row binding what the scheme takes, bound or not, drives it.
    (("b: J binds S", "t: S{!J} -> P by J", "l: S -> P by K"), "S() >> P() @ k*amount(subj_2)",
     [], [], "J, an input of it, is read nowhere"),
    # An enzyme bound, as its rows leave it, to what the step reading it does not write.
    (("k: K phosphorylates M{!X} at S1", "c: M{!X} moves from cytoplasm to nucleus",
      "p: M{pS1, @nucleus} phosphorylates A at S1"),
     "sub_2(mod_2='off') >> sub_2(mod_2='on') @ k*amount(enz_0)*amount(agent)*amount(enz_2)",
     ["x: M binds X"], ["M{pS1, @nucleus}"], {"activated_by": ["K", "M", "M"]}),
    (_ISO, "S() >> P() @ k*(amount(obj_from_0_0)+amount(subj_2))", [], [],
     {"activated_by": ["J", "K"]}),
    # Ways back, in names as in states.
    *[(rows, f"{s} >> {p} @ k*amount(subj_1)*amount(subj_2)/(1+amount(subj_0))", [], [],
       {"inhibited_by": [x], "activated_by": [y, z]}) for rows, s, p, x, y, z in (
        (_PLC, "PIP2()", "DAG() + IP3()", "PI3K", "PTEN", "PLC"),
        (("a: S{-pS1} -> S{pS1} by K", "b: S{pS1} -> S{-pS1} by PP", "l: S{-pS1} -> D by J"),
         "S(S1='u')", "D()", "K", "PP", "J"))],
    (("d1: EPP -> EP by DUSP", "d2: EP -> E by PP2A", "k1: E -> EP by M1", "k2: EP -> EPP by M2"),
     "E() >> EPP() @ k*amount(subj_2)*amount(subj_3)/(1+amount(subj_0)*amount(subj_1))", [], [],
     {"inhibited_by": ["DUSP", "PP2A"], "activated_by": ["M1", "M2"]}),
    # Ending in the form its molecule starts in.
    (_BACK, "sub_2(mod_2='on') >> sub_2(mod_2='off') "
     "@ k*amount(enz_2)/(1+amount(enz_0)+amount(subj_1))", [], ["S{pS1}"],
     {"inhibited_by": ["K", "X"], "activated_by": ["PP"]}),
    (("k: S -> SP by K", "d: SP -> D by X", "l: SP -> S by PP"),
     "SP() >> S() @ k*amount(subj_2)/(1+amount(subj_0)+amount(subj_1))", [], [],
     {"inhibited_by": ["K", "X"], "activated_by": ["PP"]}),
    # Taking a complex in a state no row binds it in.
    (_HELD, "S(S1='p', x=1) % X(s=1) >> S(S1='u', x=1) % X(s=1) @ k*amount(enz_1)", [],
     ["S{pS1, !X}"], {"activated_by": ["PP"]}),
    # A cycle entered at another point still reads the enzyme that is there.
    *[(("t: ES -> E + P", "b: E + S -> ES"), f"S() >> P() @ k*amount({x})", [], [], verdict)
      for x, verdict in (("obj_from_0_1", {"activated_by": ["E"]}),
                         ("obj_from_0", {"activated_by": ["ES"]}))],
    # A state its rows take the substrate in, that the scheme leaves out, whatever turns it.
    *[(_FREE, f"S({state}) >> P() @ k*amount(enz_0)*amount(subj_1)", apart, [], verdict)
      for apart in ([], ["x: X phosphorylates S at T2"]) for state, verdict in (
        ("S1='u'", r"also turns `S\{pT2\} -> P`, .* the states they take, `S\{-pS1, -pT2\}`"),
        ("S1='u', T2='u'", {"activated_by": ["K", "J"]}))],
    # A site neither rows nor scheme write is free: a row outside turning it makes no other form.
    *[(("i: I inhibits R", "a: R{pY1} autophosphorylates at Y2"),
       "enz(Y1='p', Y2='u') >> enz(Y1='p', Y2='p') @ k/(1+amount(subj))",
       ["z: K phosphorylates R at Y1", b], [], {"inhibited_by": ["I"]})
      for b in ("b: R{pY1} autophosphorylates at Y3", "b: K2 phosphorylates R{pY1} at Y3")],
    # Beside a last row that takes nothing away, a row changing nothing is told, in any order.
    ((_CBL[0], "x: PKX phosphorylates CBL at Y7", _CBL[1]),
     "EGFR(K1='n') >> None @ k*amount(enz_1) delete_molecules", [], [],
     r"no path leads from \['x'\] to what that makes"),
    ((_CBL[0], "x: DRUG inhibits CBL", _CBL[1]),
     "EGFR(K1='n') >> None @ k*amount(enz)/(1+amount(subj)) delete_molecules", [], [],
     {"inhibited_by": ["DRUG"], "activated_by": ["CBL"]}),
    *[(rows, _IN + f"amount(enz_{x})/(1+amount(enz_{y}))", [], [],
       {"activated_by": kinds, "inhibited_by": ["GSK3B"]}) for rows, x, y, kinds in (
        (_CTNNB1, 0, 1, ["PPX", "DVL"]),
        ((_CTNNB1[2], *_CTNNB1[:2], _CTNNB1[3]), 1, 2, ["DVL", "PPX"]))],
    # A row taking a form and a later one making it anew are two paths.
    (("a: AKT phosphorylates GSK3B at S9", "b: GSK3B{pS9} activates GSK3B",
      "c: GSK3B{-pS9} phosphorylates GYS1 at S641"),
     "GYS1(S641='u') >> GYS1(S641='p') @ k*amount(enz_0)*amount(obj)", [], [],
     {"modulated_by": ["AKT"], "activated_by": ["GSK3B"]}),
    (("a: PIP2 -> DAG + IP3 by PLCG", "b: DAG activates PIP5K", "c: PIP -> PIP2 by PIP5K",
      "d: PIP2 -> PIP3 by PI3K"), "PIP() >> PIP3() @ k/(1+amount(subj_0))", [], [],
     {"inhibited_by": ["PLCG"]}),
    (("a: EGF binds EGFR", "b: EGFR{!EGF} decreases EGFR",
      "c: EGFR{!EGF} phosphorylates ERK at T185"),
     "ERK(T185='u') >> ERK(T185='p') @ k*amount(members_0_0)*amount(members_1_0)", [], [],
     {"activated_by": ["EGF", "EGFR"]}),
    # A row on a folded form whose molecule the last row keeps.
    *[(("b: K phosphorylates S at S1", row, last), _ON + law, [], [], kinds)
      for row, last, law, kinds in (
        ("c: X activates S{pS1}", "d: J phosphorylates S{activity:on} at S2",
         "*amount(subj_1)", {"activated_by": ["X"]}),
        ("q: X binds S{pS1}", "d: J phosphorylates S{pS1, ~X} at S2",
         "/(1+amount(members_0_1))", {"inhibited_by": ["X"]}))],
    # What binds the enzyme is an input, whichever partner acts, and so is the enzyme.
    (("a: A binds M", "b: A{!M} transphosphorylates at Y1"),
     "members_1_0(Y1='u') >> members_1_0(Y1='p') @ k*amount(members_0_0)", [], [],
     {"activated_by": ["A"]}),
    (("a: X binds K", "b: Y binds K", "c: K{!X, !Y} phosphorylates M at S1"),
     "sub(mod_2='off') >> sub(mod_2='on') "
     "@ k*amount(members_0_0)*amount(members_0_1)*amount(members_1_0)", [], [],
     {"activated_by": ["X", "K", "Y"]}),
    # A tag without a position.
    (("a: K phosphorylates S at S1", "b: S{pS1, -pS} -> S{pS1, pS}"),
     "sub(mod_0='off', S='u') >> obj_to() @ k*amount(enz)", [], [], {"activated_by": ["K"]}),
    # A molecule made new says the activity a row reads of it.
    (_NEW_B, "members_1_2(b=None) + obj_from() >> obj_to(p=1) % members_1_2(b=1) "
     "@ k*amount(subj_1)", [], [], "makes B new and leaves out its activity"),
    (_NEW_B, "members_1_2(b=None) + obj_from() >> obj_to(p=1, activity='active') "
     "% members_1_2(b=1) @ k/(1+amount(subj_1))", [], [], {"inhibited_by": ["X"]}),
    # A site of a molecule the rule keeps is written on both sides or on neither.
    (("x: X binds S", "a: S{!X} -> P{!X} by E"),
     "members_1_0(x=None) + members_0_0(s=None, p=None) >> obj_to(x=1) % members_0_0(p=1) "
     "@ k*amount(subj)", [], [], "writes s of X on one side only: write `s=None`"),
    # ATP that another row spends, and one that yet another makes back.
    (_ATP[1:], "GLC() + ATP() >> G6P() + ADP() @ k*amount(subj_1)/(1+amount(subj_0))", [], [],
     {"activated_by": ["HK"], "inhibited_by": ["KHK"]}),
    (_ATP, "GLC() + ATP() >> G6P() + ADP() "
     "@ k*amount(subj_2)*(1+amount(subj_0))/(1+amount(subj_1))", [], [], "taken back by row 'a'"),
    # A row written with its molecule bound, or with the molecule its own enzyme.
    (("i: IBMX inhibits PDE4D", "d: PDE4D decreases cAMP{!PRKAR2A}"),
     "subj_1() + obj_1() >> subj_1() @ k/(1+amount(subj_0)) delete_molecules",
     ["b: PRKAR2A binds cAMP"], [], {"inhibited_by": ["IBMX"], "activated_by": ["PDE4D"]}),
    (("i: MAPK1{pT202} inhibits RAF1", "a: RAF1 autophosphorylates at S338"),
     "enz(S338='u') >> enz(S338='p') @ k/(1+amount(subj))", ["p: MEK phosphorylates MAPK1 at T202"],
     [], {"inhibited_by": ["MAPK1"]}),
    # Two rows INDRA builds rules of one name for.
    (("a: K{pS10, -pT20} activates E", "b: K{-pS10, pT20} activates E",
      "p: E phosphorylates S at S30"),
     "enz() + sub(mod_2='off') >> enz() + sub(mod_2='on') @ k*(amount(subj_0)+amount(subj_1))",
     ["m: A phosphorylates K at S10", "n: A phosphorylates K at T20"], [],
     {"activated_by": ["K", "E", "K"]}),
    # A row turning what the reaction makes to a form it does not make.
    (("a: EGF activates EGFR", "b: EGFR phosphorylates GRB2 at Y209", "c: GRB2{pY209} binds EGFR"),
     "EGFR(activity='inactive', grb2=None) + GRB2(Y209='u', egfr=None) >> "
     "EGFR(activity='inactive', grb2=1) % GRB2(Y209='p', egfr=1) @ k*amount(enz)/(1+amount(subj))",
     [], [], {"inhibited_by": ["EGF"]}),
    # Two partners one site is named for; a partner no row of the binding binds; its state.
    (("a: BRAF binds MAP2K1{~RAF1}", "c: RAF1 binds MAP2K1{~BRAF}",
      "p: MAP2K1{!BRAF} phosphorylates MAPK1 at T185"),
     "sub(mod_2='off') >> sub(mod_2='on') @ k*amount(members_0_0)/(1+amount(members_0_1))", [], [],
     {"activated_by": ["BRAF"], "inhibited_by": ["RAF1"]}),
    *[(("r: GRB2{!EGFR} phosphorylates SOS1 at S1", "m: SOS1{pS1} phosphorylates MAPK1 at T185"),
       "sub_1(mod_1='off') >> sub_1(mod_1='on') @ k*amount(enz_0)", apart, seeds,
       {"activated_by": ["GRB2"]}) for apart, seeds in (
        ([], ["GRB2{!EGFR}"]), (["b: EGFR binds GRB2", "c: ERBB2 binds GRB2"], []))],
    (("s: SRC phosphorylates TYK2 at Y1", "b: TYK2 binds STAT3",
      "p: STAT3{!TYK2{pY1}} phosphorylates MAP2K1 at S218"),
     "MAP2K1(S218='u') >> MAP2K1(S218='p') @ k*amount(enz_0)*amount(sub_0)*amount(members_1_1)",
     [], [], {"activated_by": ["SRC", "TYK2", "STAT3"]}),
])
@pytest.mark.parametrize("grounded", [False, True])
def test_a_chain_answers_alike_however_it_is_told(
        rows, scheme, apart, seeds, verdict, grounded, monkeypatch):
    """Round forty-eight, its agents named alone or with identifiers, by which INDRA names a site
    after its partner's family."""
    named = sites.get_binding_site_name
    for module in (base_agents, pysb_assembler, sites) if grounded else ():
        monkeypatch.setattr(module, "get_binding_site_name", lambda agent: (
            named(agent) if agent.db_refs else f"no_{named(agent)}"))
    build = partial(
        _build, [(rows, "fold"), *((row, "indra_default") for row in apart)], _scheme(
            _row(rows[-1])["statement"]["type"], scheme, "k", policy="fold"),
        seeds=_seeds(*seeds), grounded=grounded)
    if isinstance(verdict, dict):
        assert _kinds(_end(build())) == verdict
        return
    with pytest.raises((MechanismError, ModelUpdateError), match=verdict):
        build()


def test_a_saturation_written_as_an_exponential_hides_no_sign():
    """Round forty-eight: `1 - exp(-K)` is never negative, so the X activating K is shown to lower
    the rate beside it."""
    end = _end(_build([(("a: X activates K", "c: S -> P by K{activity:on}"), "fold")], _scheme(
        "Conversion", "obj_from() >> obj_to() @ k*(1 - exp(-amount(obj)))*exp(-amount(subj_0))",
        "k", policy="fold")))
    assert end.derived == {"activated_by_0": "inhibited_by"}


@pytest.mark.parametrize("rows, scheme, apart, seeds, verdict", [
    # A way back that spends a cofactor, or gives off a by-product, the reaction does not.
    (("a: G6P -> GLC by G6PC", "b: GLC + ATP -> G6P + ADP by HK1"),
     "obj_from_0() >> obj_to_0() @ k*amount(subj_0)/(1+amount(subj_1))", [], [],
     "taken back by row 'b', .*, which changes more than it does"),
    (("a: GLC + ATP -> G6P + ADP by HK1", "b: G6P -> GLC + PI by G6PC"),
     "GLC() + ATP() >> G6P() + ADP() @ k*amount(subj_0)/(1+amount(subj_1))", [], [],
     "taken back by row 'b', .*, which changes more than it does"),
    (("a: GLC + ATP -> G6P + ADP by HK1", "b: G6P -> GLC by G6PC", "c: G6P -> F6P by GPI",
      "d: F6P -> G6P by PMM1"),
     "GLC() + ATP() >> G6P() + ADP() @ "
     "k*amount(subj_0)*(1+amount(subj_3))/(1+amount(subj_1))/(1+amount(subj_2))", [], [],
     {"activated_by": ["HK1", "PMM1"], "inhibited_by": ["G6PC", "GPI"]}),
    (("a: F6P + ATP -> FBP + ADP by PFKL", "b: FBP -> F6P + PI by FBP1",
      "c: FBP -> DHAP + G3P by ALDOA"),
     "F6P() + ATP() >> DHAP() + G3P() + ADP() @ "
     "k*amount(subj_0)*amount(subj_2)/(1+amount(subj_1))", [], [],
     {"activated_by": ["PFKL", "ALDOA"], "inhibited_by": ["FBP1"]}),
    # A drain of the molecule a dimer is made of twice; a dimer's product and drains, each whole.
    (("d: NEDD4 decreases EGFR", "b: EGFR binds EGFR"),
     "EGFR(egfr=None) + EGFR(egfr=None) >> EGFR(egfr=1) % EGFR(egfr=1) @ k/(1+amount(subj))",
     [], [], {"inhibited_by": ["NEDD4"]}),
    # SRC makes the dimer with one mark, and marks it again.
    *[(("a: EGFR binds EGFR", "b: SRC phosphorylates EGFR{!EGFR} at Y845"),
       f"EGFR(egfr=None, Y845='u') + EGFR(egfr=None, Y845='u') >> EGFR(egfr=1, Y845='{x}') % "
       f"EGFR(egfr=1, Y845='{y}') @ k*amount(enz)", [], [], {"activated_by": ["SRC"]})
      for x, y in ("pu", "up")],
    (("a: R{pY1, !R{pY1}} -> R{-pY1, !R{-pY1}} by PP",
      "b: R{pY1, !R{pY1}} -> R{pY1, !R{-pY1}} by U"),
     "R(Y1='p', r=1) % R(Y1='p', r=1) >> R(Y1='u', r=1) % R(Y1='u', r=1) @ "
     "k*amount(subj_0)/(1+amount(subj_1))", [], ["R{pY1, !R{pY1}}"],
     {"activated_by": ["PP"], "inhibited_by": ["U"]}),
    (("a: R{pY1, !R{-pY1}} -> R{-pY1, !R{-pY1}} by K1",
      "b: R{-pY1, !R{-pY1}} -> R{pY1, !R{pY1}} by K2"),
     "R(Y1='p', r=1) % R(Y1='u', r=1) >> R(Y1='p', r=1) % R(Y1='p', r=1) @ "
     "k*amount(subj_0)*amount(subj_1)", [], ["R{pY1, !R{-pY1}}"], {"activated_by": ["K1", "K2"]}),
    # Two rows on a molecule another makes; a kinase of what acts twice; a row taking none of the
    # form the scheme does.
    (("a: I increases U", "b: J phosphorylates U at T1", "c: W phosphorylates U at T2",
      "d: S -> P by U{pT1, pT2}"),
     "S() >> P() @ k*amount(subj_0)*amount(enz_1)*amount(enz_2)", [], [],
     {"activated_by": ["I", "J", "W"]}),
    (("m: M -> MP by K", "n: K -> KI by MP", "e: E -> EP by MP"),
     "E() >> EP() @ k*amount(subj_0)*amount(obj_from_0)", [], [], {"activated_by": ["K", "M"]}),
    (("a: SRC phosphorylates EGFR{-pT678} at Y845", "b: EGFR{pY845} autophosphorylates at Y1068",
      "c: PRKCA phosphorylates EGFR at T678"),
     "EGFR(Y845='u',Y1068='u',T678='u') >> EGFR(Y845='p',Y1068='p',T678='u') @ "
     "k/(1+amount(enz_2))", [], [], {"inhibited_by": ["PRKCA"]}),
    # The marked form taken, its kinase beside.
    (("a: RB1P -> RB1 + PI by PPP1CA", "b: RB1 -> RB1P by CDK4"),
     "RB1P() >> RB1() + PI() @ k/(1+amount(subj_1))", [], [], {"inhibited_by": ["CDK4"]}),
    (("a: RB1{pS807} -> RB1{-pS807} + PI by PPP1CA", "b: CDK4 phosphorylates RB1 at S807"),
     "RB1(S807='p') >> RB1(S807='u') + PI() @ k/(1+amount(enz))", [], ["RB1{pS807}"],
     {"inhibited_by": ["CDK4"]}),
    (("a: S{pS1} -> P by PP", "b: S{pS1} -> S{-pS1} by E3", "c: S{-pS1} -> S{pS1} by E1"),
     "S(S1='p') >> P() @ k*amount(subj_0)*amount(subj_2)/(1+amount(subj_1))", [], ["S{pS1}"],
     {"activated_by": ["PP", "E1"], "inhibited_by": ["E3"]}),
    (("a: GSK3B phosphorylates CTNNB1{pS45} at T41", "b: PPP2CA dephosphorylates CTNNB1 at T41",
      "c: CSNK1A1 phosphorylates CTNNB1{mut:S33Y} at S45"),
     "CTNNB1(S45='u',T41='u',S33='Y') >> CTNNB1(S45='p',T41='p',S33='Y') @ k/(1+amount(enz_1))",
     [], ["CTNNB1{mut:S33Y}"], {"inhibited_by": ["PPP2CA"]}),
    (("a: ATP + S{-pS1, -pT2} -> ADP + S{pS1, -pT2} by AKT1", "b: J phosphorylates S{pS1} at T1",
      "c: M phosphorylates S at T2"),
     "S(S1='u',T1='u',T2='u') + ATP() >> S(S1='p',T1='p',T2='u') + ADP() @ k/(1+amount(enz_2))",
     [], [], {"inhibited_by": ["M"]}),
    # An input is read in the form its row takes.
    (("a: B -> A{pS1}", "b: A{pS1} phosphorylates S at S2", "c: A{pS1} + A{-pS1} -> D",
      "u: D -> A{pS1} + A{-pS1}"),
     "S(S2='u') >> S(S2='p') @ k*amount(obj_from_0)/(1+amount(obj_from_1_2))", [], [],
     {"activated_by": ["B"], "inhibited_by": ["A"]}),
    # An enzyme written on both sides of its row; a rival form of what is taken; a complex by
    # either of its molecules.
    (("a: SP -> S by PP", "b: S + K -> SP + K"),
     "SP() >> S() @ k*amount(subj)/(1+amount(obj_from_1_1))", [], [],
     {"activated_by": ["PP"], "inhibited_by": ["K"]}),
    (("a: X -> I by E1", "b: E2 + I -> P + E2"),
     "X() >> P() @ k*amount(subj)*amount(obj_from_0_1)", [], [], {"activated_by": ["E1", "E2"]}),
    (("a: SP -> S by PP", "b: K + S -> KS", "c: KS -> K + SP", "d: SP + H -> S by PPB"),
     "SP() >> S() @ k*amount(subj_0)*(1+amount(subj_3))/(1+amount(obj_from_0_1))", [], [],
     {"activated_by": ["PP", "PPB"], "inhibited_by": ["K"]}),
    (("a: SC{!K, ~S} + S{~SC} -> SC{!K, !S}", "b: SC{~K, ~S} + S{~SC} -> SC{~K, !S}",
      "c: SC{~K, !S} -> SC{~K, ~S} + S{~SC}"),
     "S(sc=None) + SC(k=1, s=None) % K(sc=1) >> SC(k=1, s=2) % K(sc=1) % S(sc=2) @ k",
     ["m: K binds SC{~S}"], [], r"SC\{~K, ~S\}, an input of it, is read nowhere"),
    (("a: C{!F} -> F{~C} + C{~F}", "b: C{!F} -> F{~C} by K2"),
     "F(c=1) % C(f=1) >> F(c=None) @ k*amount(subj)", ["m: F binds C"], [],
     {"activated_by": ["K2"]}),
    # Another source whose last row turns back a drain; the decay of a side product.
    (("a: S -> A by T", "b: A -> B by K", "c: C -> B by J", "d: B + B -> A by PP"),
     "S() >> A() @ k*(amount(subj_0)+amount(subj_2)*amount(subj_3))/(1+amount(subj_1))", [], [],
     "by row 'c' and 'd', its rows do another way, `2 C -> A`"),
    (("a: T increases A", "b: A -> B by K", "c: A -> D by J", "d: D is degraded"),
     "None >> B() @ k*amount(subj_0)/(1+amount(subj_2))", [], [], r"no path leads from \['d'\]"),
    # Feedback through the product, beside a second activator; a control row, whatever stands apart.
    (("f: S{pS1} inhibits K", "x: X activates K", "p: K phosphorylates S at S1"),
     "sub_2(mod_2='off') >> sub_2(mod_2='on') @ k*amount(subj_1)/(1+amount(subj_0))", [], [],
     {"inhibited_by": ["S"], "activated_by": ["X"]}),
    (("f: KA -> K by SP", "x: K -> KA by X", "p: S -> SP by KA"),
     "obj_from_2() >> obj_to_2() @ k*amount(subj_1)/(1+amount(subj_0))", [], [],
     {"inhibited_by": ["SP"], "activated_by": ["X"]}),
    (("r0: U inhibits M", "r1: Q -> M by X"),
     "obj_from_0_1() >> obj_to_0_1() @ k*amount(subj_1)*amount(subj_0)",
     ["o: V activates M", "z: M{activity:on} phosphorylates Z at S1"], [],
     r"no path leads from \['r0'\]"),
    # A form a rival makes; two molecules of a kind; `act`; more ways round than are followed.
    (("r: F + C -> E", "s: B phosphorylates F at S1"),
     "sub_1(mod_1='off') >> sub_1(mod_1='on') @ "
     "k*amount(enz_1)*(1+amount(obj_to_0))/(1+amount(obj_from_1_0))", [], [],
     "reads E, which drives its reaction by none of its rows"),
    (("t: EGFR{!EGF} + EGFR{~EGF, -pY1068} -> EGFR{!EGF} + EGFR{~EGF, pY1068}",
      "g: EGFR{pY1068} phosphorylates GAB1 at Y627"),
     "sub_1(mod_1='off') >> sub_1(mod_1='on') @ k*amount(obj_from_0_0)", ["b: EGF binds EGFR"], [],
     {"activated_by": ["EGFR"]}),
    (("x: EGF activates SOS", "r: SOS activates RAS"),
     "obj_1(act='inactive') >> obj_1(act='active') @ k*amount(subj_0)", [], [],
     {"activated_by": ["EGF"]}),
    (("k1: K1 phosphorylates S at S1", "k2: K2 phosphorylates S at S2",
      "k3: K3 phosphorylates S at S3", "k4: K4 phosphorylates S at S4",
      "p1: P1 dephosphorylates S at S1", "p2: P2 dephosphorylates S at S2",
      "p3: P3 dephosphorylates S at S3", "c: S{pS1, pS2, pS3, pS4} -> R"),
     "S(S1='u', S2='u', S3='u', S4='u') >> R() @ k", [], [],
     "its rows make more forms, or ways through them, than a binding follows"),
    # What a rule gives back, however it is written.
    (("b: A binds B", "p: A{!B} phosphorylates S at S1"),
     "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ k*amount(members_1_0)",
     ["q: A binds B"], [], {"activated_by": ["B", "A"]}),
    (("b: A binds B", "p: A{!B} phosphorylates S at S1"),
     "enz_1() + sub_1(mod_1='off') >> members_1_0(a=1) % members_0_0(b=1) + sub_1(mod_1='on') @ "
     "k*amount(members_1_0)", ["q: A binds B"], [], {"activated_by": ["B", "A"]}),
    (("b: A binds B", "p: A{!B} phosphorylates S at S1"),
     "members_0_0(b=1) % members_1_0(a=1) + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ "
     "k*amount(members_1_0)", ["q: A binds B"], [], {"activated_by": ["B", "A"]}),
    (("b: A binds B", "p: A{!B} phosphorylates S at S1"),
     "members_0_0(b=1) % members_1_0(a=1) + sub_1(mod_1='off') >> members_1_0(a=1) % "
     "members_0_0(b=1) + sub_1(mod_1='on') @ k*amount(members_1_0)", ["q: A binds B"], [],
     {"activated_by": ["B", "A"]}),
    (("k: K{pS9} phosphorylates S at S1", "m: S{pS1} phosphorylates T at T1"),
     "K(S9='p') + sub_1(mod_1='off') >> K(S9='p') + sub_1(mod_1='on') @ k", [], ["K{pS9}"],
     {"activated_by": ["K"]}),
    # A folded form, seeded or not; the reaction's own product.
    *[(("r: MEK -> MEKP by RAF", "m: MEKP phosphorylates ERK at T185"),
       "sub(mod_1='off') >> sub(mod_1='on') @ k*amount(subj)*amount(enz)", [], seeds,
       {"activated_by": ["RAF", "MEKP"]}) for seeds in ([], ["MEKP"])],
    (("a: E + S -> ES", "c: ES -> E + P"),
     "S() >> P() @ k*amount(obj_from_0_0)/(1+amount(obj_to_1_1))", [], [],
     {"activated_by": ["E"]}),
    # A by-product beside a second route.
    (("p: A -> B", "q: A -> C + W", "r: C -> B"),
     "obj_from_0_0() >> obj_to_0_0() @ k", [], [], {}),
    # The mark a product carries, taken off it.
    (("a: P phosphorylates B at S1", "b: B{!A, pS1} -> B{!A, -pS1} by Q", "c: A binds B{pS1}",
      "z: K phosphorylates A{!B} at S2"),
     "A(b=None, S2='u') + B(a=None, S1='u') >> A(b=1, S2='p') % B(a=1, S1='p') @ "
     "k*amount(enz_3)/(1+amount(subj))", [], [], {"inhibited_by": ["Q"], "activated_by": ["K"]}),
    (("a: PIP3 -> PIP2 by PTEN", "b: PIP2 + ATP -> PIP3 + ADP by PIK3CA",
      "c: PIK3R1 inhibits PIK3CA"),
     "PIP3() >> PIP2() @ k*amount(subj_0)*(1+amount(subj_2))/(1+amount(subj_1))", [], [],
     "taken back by row 'b', .*, which changes more than it does"),
])
def test_a_chain_answers_as_round_forty_nine_found_it_should(rows, scheme, apart, seeds, verdict):
    """Round forty-nine."""
    def build():
        return _build([(rows, "fold"), *((row, "indra_default") for row in apart)], _scheme(
            _row(rows[-1])["statement"]["type"], scheme, "k", policy="fold"), seeds=_seeds(*seeds))
    if isinstance(verdict, dict):
        end = _end(build())
        assert _kinds(end) == verdict and {*end.derived} <= {"modulated_by_0"}
        return
    with pytest.raises((MechanismError, ModelUpdateError), match=verdict):
        build()


_COST = "taken back by row 'b', .*, which changes more than it does"
_SCAFFOLD = ("b: APBB1 binds APP", "p: K phosphorylates APP{!APBB1} at S1",
             "z: APP{pS1} -> CTF by BACE")


@pytest.mark.parametrize("rows, scheme, verdict", [
    # A form no row makes is there where a row needs it, one another row makes is made of what is
    # there, and in a loop every form is, whichever is written first.
    (("y: MEK phosphorylates ERK at Y187", "e: ERK{pT185, pY187} phosphorylates ELK1 at S383"),
     "ELK1(S383='u') >> ELK1(S383='p') @ k*amount(enz_0)", {"activated_by": ["MEK"]}),
    (("y: DUSP6 dephosphorylates ERK at Y187",
      "e: ERK{pT185, pY187} phosphorylates ELK1 at S383"),
     "ELK1(S383='u') >> ELK1(S383='p') @ k/(1+amount(enz_0))", {"inhibited_by": ["DUSP6"]}),
    (("a: K phosphorylates S at S1", "p: P dephosphorylates S at S1",
      "b: S{pS1} phosphorylates M at T1"),
     "M(T1='u') >> M(T1='p') @ k*amount(enz_0)/(1+amount(enz_1))",
     {"activated_by": ["K"], "inhibited_by": ["P"]}),
    (("a: A -> B by X", "b: B -> C by Y", "c: C -> A by Z", "m: C phosphorylates M at T1"),
     "M(T1='u') >> M(T1='p') @ k*amount(subj_0)*amount(subj_1)/(1+amount(subj_2))",
     {"activated_by": ["X", "Y"], "inhibited_by": ["Z"]}),
    (("a: A -> B by J", "b: B -> C by K"), "B() >> C() @ k*amount(subj_0)*amount(subj_1)",
     "takes `B`, which row 'a' makes: write that row a step of it"),
    (("a: J increases A", "b: A -> B by K"), "A() >> B() @ k*amount(subj_0)*amount(subj_1)",
     "takes `A`, which row 'a' makes: write that row a step of it"),
    # Undoing another row (A{!B} -> K + B) makes it no less a source of what the reaction takes.
    (("a: A -> K + B", "b: A + B -> A{!B}", "c: B binds D"),
     "B(d=None) + D(b=None) >> B(d=1) % D(b=1) @ k*(1+amount(obj_from_0))",
     "takes `B`, which row 'a' makes: write that row a step of it"),
    # What a folded row takes from another is read.
    (("a: A -> K + B", "b: A + B -> A{!B}", "c: B binds D"),
     "A(b=None) + D(b=None) >> K() + B(a=None, d=1) % D(b=1) @ k/(1+amount(obj_from_0))",
     "row 'b' folds into its rate .* B, an input of it, is read nowhere"),
    # A conversion frees the scaffold it leaves out, or the scheme uses it up.
    (_SCAFFOLD, "APP(S1='u', apbb1=None) >> CTF() "
     "@ k*amount(enz)*amount(members_0_0)*amount(subj)",
     {"activated_by": ["APBB1", "K", "BACE"]}),
    (_SCAFFOLD, "APP(S1='u', apbb1=None) + APBB1(app=None) >> CTF() @ k*amount(enz)*amount(subj)",
     {"activated_by": ["K", "BACE"]}),
    # A row undoing the reaction and nothing else is its way back; one that also changes what the
    # reaction leaves alone is no part of it, whatever the rate.
    (("a: G6P -> GLC by G6PC", "b: GLC -> G6P by HK1"),
     "G6P() >> GLC() @ k*amount(subj_0)/(1+amount(subj_1))",
     {"activated_by": ["G6PC"], "inhibited_by": ["HK1"]}),
    (("a: PIP2 + ATP -> PIP3 + ADP by PIK3CA", "b: PIP3 -> PIP2 by PTEN"),
     "PIP2() + ATP() >> PIP3() + ADP() @ k*amount(subj_0)/(1+amount(subj_1))",
     {"activated_by": ["PIK3CA"], "inhibited_by": ["PTEN"]}),
    (("a: G6P -> GLC by G6PC", "b: GLC + ATP -> G6P + ADP by HK1"),
     "G6P() >> GLC() @ k*amount(subj_0)*amount(subj_1)", _COST),
    (("a: PIP2 -> PIP3 by PIK3CA", "b: PIP3 -> PIP2 + PI by PTEN"),
     "PIP2() >> PIP3() @ k*amount(subj_0)/(1+amount(subj_1))", _COST),
    (("a: PIP2 + ATP -> PIP3 + ADP by PIK3CA", "b: PIP3 + H2O -> PIP2 + PI by PTEN"),
     "PIP2() + ATP() >> PIP3() + ADP() @ k*amount(subj_0)*(1+amount(subj_1))", _COST),
    (("a: GLC + ATP -> G6P + ADP by HK1", "b: PEP + ADP -> PYR + ATP by PKM"),
     "GLC() + ATP() >> G6P() + ADP() @ k*amount(subj_0)*(1+amount(subj_1))", _COST),
    # What the reaction makes, read by its rate.
    (("f: S{pS1} activates K", "p: K phosphorylates S at S1"),
     "sub(mod_1='off') >> sub(mod_1='on') @ k*(1+amount(subj_0))", {"activated_by": ["S"]}),
    (("g: CLOCK binds BMAL", "p: CLOCK{!BMAL} increases PER", "q: PER decreases BMAL"),
     "None >> obj_1() @ k*amount(members_0_0)/(1+amount(subj_2))",
     {"activated_by": ["CLOCK"], "inhibited_by": ["PER"]}),
    (("a: A -> B by E", "i: B inhibits E", "b: B -> C by F"),
     "A() >> B() @ k/(1+amount(subj_2))/(1+amount(subj_1))", {"inhibited_by": ["B", "F"]}),
    (("a: A -> B by J", "z: Z decreases B", "i: B inhibits J"),
     "A() >> B() @ k/(1+amount(subj_1))/(1+amount(subj_2))", {"inhibited_by": ["B", "Z"]}),
    (("a: A -> B by E", "b: B -> C by F"), "A() >> B() @ k*amount(subj_0)/(1+amount(subj_1))",
     {"activated_by": ["E"], "inhibited_by": ["F"]}),
    (("a: A -> B by E", "b: B -> C by F"), "A() >> B() @ k*amount(subj_0)",
     r"F, an input of it, is read nowhere"),
])
def test_a_chain_answers_on_what_its_reaction_takes_and_makes(rows, scheme, verdict):
    """What is there, and what takes it back, are read off the net reaction and the rows."""
    def build():
        return _build([(rows, "fold")], _scheme(
            _row(rows[-1])["statement"]["type"], scheme, "k", policy="fold"))
    if isinstance(verdict, dict):
        end = _end(build())
        assert _kinds(end) == verdict and not end.derived
        return
    with pytest.raises((MechanismError, ModelUpdateError), match=verdict):
        build()


def test_a_rate_moving_against_its_feedback_says_so():
    """S{pS1} inhibiting its own kinase, under a rate that rises with it."""
    rows = ("f: S{pS1} inhibits K", "x: X activates K", "p: K phosphorylates S at S1")
    end = _end(_build([(rows, "fold")], _scheme(
        "Phosphorylation", "sub_2(mod_2='off') >> sub_2(mod_2='on') @ "
        "k*amount(subj_1)*(1+amount(subj_0))", "k", policy="fold")))
    assert _kinds(end) == {"inhibited_by": ["S"], "activated_by": ["X"]}
    assert end.derived == {"inhibited_by_0": "activated_by"}


_SPLIT = ("p: PIP2 -> DAG + IP3 by PLCG1", "g: DAG -> PA by DGKA", "i: IP3 -> IP4 by ITPKA")
_TWICE = ("a: ERK + ATP -> ERKp + ADP by MEK", "b: ERKp + ATP -> ERKpp + ADP by MEK2")
_SPRY = ("a: RAF phosphorylates MEK at S218", "b: MEK{pS218} phosphorylates ERK at T185",
         "c: SPRY{pY55} inhibits RAF")
_SPRY_LAW = ("sub_1(mod_1='off') >> sub_1(mod_1='on') "
             "@ k*amount(enz_0)/(1+amount(subj_2)/Ki)")


def _answers(rows, scheme, apart, verdict):
    """The joined ``rows`` under ``scheme``, beside ``apart``: ``verdict``'s kinds, or refused."""
    def build():
        return _build([(rows, "fold"), *((row, "indra_default") for row in apart)], _scheme(
            _row(rows[-1])["statement"]["type"], scheme, *(
                ("k", "Ki") if "Ki" in scheme else ("k",)), policy="fold"))
    if isinstance(verdict, dict):
        end = _end(build())
        kinds = _kinds(end)
        assert {kind: [x for x in kinds.get(kind, ()) if x in of]
                for kind, of in verdict.items()} == verdict and all(
            of.startswith("modulated_by") for of in end.derived), kinds
        return
    with pytest.raises((MechanismError, ModelUpdateError), match=verdict):
        build()


@pytest.mark.parametrize("rows, scheme, apart, verdict", [
    # What the scheme also runs on that its rows turn to a form it runs on adds no step.
    *[(("p: PRKACA phosphorylates RAF1 at S259", "d: PPP2CA dephosphorylates RAF1 at S259",
        f"s: SRC phosphorylates RAF1{{{form}}} at Y341"), f"RAF1({site}Y341='u') >> "
       f"RAF1({site}Y341='p') @ k*amount(enz_2)*amount(enz_{up})/(1+amount(enz_{1 - up}))", (),
       {"inhibited_by": [down], "activated_by": kinds}) for form, site, up, down, kinds in (
        ("-pS259", "", 1, "PRKACA", ["PPP2CA", "SRC"]),
        ("-pS259", "S259='u', ", 1, "PRKACA", ["PPP2CA", "SRC"]),
        ("pS259", "", 0, "PPP2CA", ["PRKACA", "SRC"]))],
    (("z: YWHAB binds ATM", "f: PDPK1 phosphorylates ATM{~YWHAB} at Y551",
      "x: ATM{!YWHAB} -> ATM{~YWHAB} + YWHAB{~ATM} by CSNK2A1"),
     "ATM(Y551='u') >> ATM(Y551='p') @ k*amount(enz)", (), "row 'z' .*YWHAB, an input of it"),
    # More of some of what it makes and less of none drives it, less of some and more of none
    # slows it, and both, on one path or two, is unsigned; one source of some is a reaction of its
    # own.
    ((*_SPLIT, "a: PRKCA activates DGKA"), "PIP2() >> PA() + IP4() @ k*(1+amount(subj_3))", (),
     {"activated_by": ["PRKCA"]}),
    ((*_SPLIT, "m: PMA activates PRKCA", "a: PRKCA activates DGKA", "b: PRKCA inhibits ITPKA"),
     "PIP2() >> PA() + IP4() @ k*(1+amount(subj_3))", (), {"modulated_by": ["PMA"]}),
    ((_SPLIT[0], _SPLIT[2], "g: DAG -> PA by DGKA{pS20}", "a: CSNK2A1 phosphorylates DGKA at S10",
      "b: GSK3B phosphorylates DGKA{pS10} at S20"),
     "PIP2() >> PA() + IP4() @ k*amount(enz_3)*amount(enz_4)", (),
     {"activated_by": ["CSNK2A1", "GSK3B"]}),
    (("p: FKBP1A{-pS521} + ATP -> FKBP1A{pS521} + ADP by RAF1",
      "v: PTPN1 dephosphorylates FKBP1A at S521", "r: APC inhibits PTPN1"),
     "FKBP1A(S521='u') + ATP() >> FKBP1A(S521='p') + ADP() @ k*amount(subj_0)*amount(subj_2)", (),
     {"activated_by": ["RAF1", "APC"]}),
    # A loss ends in the step losing it: what takes the complex apart is a way back.
    (("e: PSMD4 decreases TP53{!MDM2}", "s: MDM2 binds TP53",
      "w: TP53{!MDM2} -> TP53{~MDM2} + MDM2{~TP53} by USP7"),
     "TP53(mdm2=None) >> None @ k*amount(subj_0)*amount(members_0_1)/(1+amount(subj_2))", (),
     {"activated_by": ["PSMD4", "MDM2"], "inhibited_by": ["USP7"]}),
    # A step turned back is, whatever that spends; the reaction taken back is not.
    *[((*_TWICE, back), "ERK() + ATP() + ATP() >> ERKpp() + ADP() + ADP() @ k/(1+amount(subj_2))",
       (), {"inhibited_by": ["MKP3"]}) for back in (
        "c: ERKpp + H2O -> ERKp + PI by MKP3", "c: ERKp + H2O -> ERK + PI by MKP3")],
    (("h: GLC + ATP -> G6P by HK1", "g: G6P + ATP -> GLC by J"),
     "GLC() + ATP() >> G6P() @ k*amount(subj_0)/(1+amount(subj_1))", (),
     "taken back by row 'g', `ATP \\+ G6P -> GLC`, which changes more"),
    # Another source, however far from the product or by way of what the reaction takes.
    (("a: GLC -> G6P by HK1", "b: G6P -> F6P by GPI", "c: F6P -> FBP by PFKL",
      "d: G1P -> G6P by PGM1"), "GLC() >> FBP() @ k*amount(subj_3)", (),
     "by row 'd', its rows do another way, `G1P -> FBP`"),
    (("a: S -> I by E", "b: I -> P by F", "c: X + I -> S + S by G"),
     "S() >> P() @ k*amount(subj_2)", (), "which row 'c' makes: write that row a step of it"),
    (("b: CHEK1 phosphorylates CDKN1B{!CHEK1, pT692} at Y961", "z: CHEK1 binds CDKN1B",
      "x: RPS6KA1 phosphorylates CDKN1B at T692"),
     "CDKN1B(Y961='u', T692='p') >> CDKN1B(Y961='p', T692='p') @ k*amount(enz_2)", (),
     r"takes `CDKN1B\{pT692\}`, which row 'x' makes"),
    # A row turning only a form the scheme leaves out is on no path of its.
    (("a: K1 phosphorylates S at S1", "b: S{pS1} -> W by Z",
      "c: PP dephosphorylates S{pT2} at S1"),
     "S(S1='u', T2='u') >> W() @ k*amount(enz_0)/(1+amount(enz_2))", (),
     r"no path leads from \['c'\]"),
    # F binding the C the steps turn and make anew, letting go of F, is no way back.
    (("a: F binds C", "b: C + NAD -> D + NADH by G", "d: D + NAD -> C + NADH by F"),
     "NAD() + NAD() >> NADH() + NADH() @ k*amount(subj_1)*amount(subj_2)", (),
     r"no path leads from \['a'\]"),
    # Nor is E binding an A others turn bound or free, whatever they spend.
    *[(("a: E binds A", "b: A -> B by E", f"c: {row} by F", "d: B{-pS1} -> B{pS1} by C"),
       "A() >> B(S1='p') @ k*(1+amount(members_0_0))", (), r"no path leads from \['a'\]")
      for row in ("A -> C", "A + NAD -> C + NADH")],
    # An enzyme its complex gives back drives the reaction by a side exit too.
    (("a: K + S -> KS", "b: KS -> K + P", "c: H + K -> HK", "d: HK + I -> H + KI"),
     "S() >> P() @ k*amount(obj_from_0_0)/(1+amount(obj_from_0_2))/(1+amount(obj_from_1_3))", (),
     {"activated_by": ["K"], "inhibited_by": ["H", "I"]}),
    # A partner of what is used up may be too, one of two or all, where the scheme writes it.
    *[(("b: APBB1 binds APP", "k: K phosphorylates APP{!APBB1} at S1", last),
       f"APP(S1='u', apbb1=None) + APBB1(app=None) >> {end}() @ k*amount(enz_1)*amount(subj_2)"
       .replace("None()", "None"), (), {"activated_by": ["K", "E"]}) for last, end in (
        ("z: E decreases APP{pS1}", "None"), ("z: APP{pS1} -> CTF by E", "CTF"))],
    (("b: APBB1 binds APP", "k: K phosphorylates APP{!APBB1} at S1", "z: APP{pS1} -> CTF by E"),
     "members_1_0(mod_1='off') + members_0_0() >> CTF() @ k*amount(enz_1)*amount(subj_2)", (),
     r"write the states they take, `APBB1\{~APP\} \+ APP\{-pS1, ~APBB1\}`"),
    (("b: A binds X", "z: A{!X} -> P + X by E"),
     "members_0_0(x=None) >> P() + X(a=None) @ k*amount(subj)*amount(members_1_0)", (),
     "the nearest they come is `A -> P`"),
    # A molecule named as a role is.
    (("a: SRC phosphorylates TP53{!Enz} at S25", "c: Enz binds TP53"),
     "Enz(tp53=None) + TP53(S25='u', enz=None) >> Enz(tp53=1) % TP53(S25='p', enz=1) "
     "@ k*amount(enz_0)", (), {"activated_by": ["SRC"]}),
    (("a: S + ATP -> I1 + ADP", "b: I1 + ATP -> I2 + ADP", "c: ADP + PEP -> ATP + PYR",
      "d: E + N -> EN"),
     "S() + PEP() + PEP() + E() + N() >> I2() + PYR() + PYR() + EN() @ k", (),
     r"write one of `S \+ 2 PEP -> I2 \+ 2 PYR` and `E \+ N -> EN`"),
    # What a row apart makes, of what the reaction makes too, is there for its rate.
    *[(_SPRY, _SPRY_LAW, (row,), {"activated_by": ["RAF"], "inhibited_by": ["SPRY"]}) for row in (
        "d: ERK{pT185} phosphorylates SPRY at Y55", "d: ERK phosphorylates SPRY at Y55")],
    *[((*_SPRY[:2], f"c: ERK{{{form}}} inhibits RAF"), _SPRY_LAW, (
        "s: SRC phosphorylates ERK at S9",), {"activated_by": ["RAF"], "inhibited_by": ["ERK"]})
      for form in ("pT185", "pT185, pS9", "pT185, -pS9")],
    *[(("a: A -> S", "p: K phosphorylates S at S1"), "A() >> S(S1='p') @ k*amount(sub_1)", apart,
       {}) for apart in ((), ("s: SRC phosphorylates S at S9",), (
           "s: PP dephosphorylates S at S1",))],
    (_SPRY, _SPRY_LAW, (), r"reads `amount\(SPRY\(Y55='p'\)\)`, but nothing in the model forms it"),
    # All a conversion gives back acts, in whatever order it is written, and what it makes more of.
    *[((f"d: D inhibits {name}", f"r: {row}"), f"{takes} @ k/(1+amount(subj_0))", (),
       {"inhibited_by": ["D"]}) for name, row, takes in (
        *((name, "X + E1 + E2 -> Y + E1 + E2", "X() >> Y()") for name in ("E1", "E2")),
        ("A", "C + A -> A + A", "C() >> A()"))],
    # A molecule given back as it was taken is, beside one made new, in whatever order.
    *[((f"a: X + E{{pS1}} -> Y + {made}", "b: Y -> P"),
       "X() >> P() + E(S1='p') @ k*amount(obj_from_1_0)", (), "the nearest they come is `X -> P")
      for made in ("E + E{pS1}", "E{pS1} + E")],
    (("a: A -> A", "b: B -> B"), "A() >> A() @ k", (), "none of its rows changes anything"),
    # The form to write where the binding folds away what the scheme takes.
    (("a: S{-pS1} -> S{pS1} by K", "b: S{pS1} -> P by J", "w: S{pS1} -> S{-pS1} by PP"),
     "S(S1='p') >> P() @ k*amount(subj_0)*amount(subj_1)/(1+amount(subj_2))", (),
     r"its row 'a' makes, folded away: in its scheme write what that row takes, `obj_from_0\(\)`"),
])
def test_a_chain_answers_as_round_fifty_found_it_should(rows, scheme, apart, verdict):
    """Round fifty."""
    _answers(rows, scheme, apart, verdict)


_PIP2 = ("p: PIP2 -> DAG + IP3 by PLCG1", "g: DAG + ATP -> PA + ADP by DGKA",
         "i: IP3 -> IP4 by ITPKA")


@pytest.mark.parametrize("rows, scheme, apart, verdict", [
    # What only uses the product up is no way back, of a making of nothing or of a complex.
    *[((first, last), f"None >> {made}() @ k*amount(subj_0)", (), r"no path leads from \['b'\]")
      for first, last, made in (
        ("a: J increases A", "b: A -> B", "A"), ("a: J increases A", "b: A is degraded", "A"))],
    (("a: K + S -> KS", "b: KS -> K + P", "c: P -> X"),
     "S() >> P() @ k*amount(obj_from_0_0)", (), r"no path leads from \['c'\]"),
    # But for what it takes with it, an inhibitor.
    *[(rows, f"None >> {made}() @ k*amount(subj_0){by}", (), verdict) for rows, made, x in (
        (("a: TP53 increases MDM2", "b: MDM2 + MDMX -> MM"), "MDM2", "MDMX"),
        (("a: J increases E", "b: E + S -> ES", "c: ES -> E + P"), "E", "S"))
      for by, verdict in (("", f"{x}, an input of it, is read nowhere"), (
          "/(1+amount(obj_from_1_1))",
          {"activated_by": [rows[0].split()[1]], "inhibited_by": [x]}))],
    # Taking the product up slows it, whatever else that leaves less of.
    (("a: A -> B by Z", "b: B -> A by E", "c: B -> P by J"),
     "A() >> B() @ k*amount(subj_0)/(1+amount(subj_2))/(1+amount(subj_1))", (),
     {"activated_by": ["Z"], "inhibited_by": ["E", "J"]}),
    # A way back of more than one row, by whatever its rows spend or another row takes of them.
    *[(("a: R -> RP by K", "b: RP -> RI by ARRB1", "c: RI -> R by PP2A", *more),
       "R() >> RP() @ k*amount(subj_0)*(1+amount(subj_2))/(1+amount(subj_1))", (),
       {"activated_by": ["K"], "inhibited_by": ["ARRB1"]}) for more in (
        (), ("d: RI is degraded",))],
    (("a: S -> P by M", "b: P -> Q by L", "c: Q -> P by Z"),
     "S() >> Q() @ k*amount(subj_0)*amount(subj_1)/(1+amount(subj_2))", (),
     {"activated_by": ["M", "L"], "inhibited_by": ["Z"]}),
    ((_PIP2[0], _PIP2[1], "h: PA + H2O -> DAG + PI by PLPP1"),
     "PIP2() + ATP() >> IP3() + PA() + ADP() @ k*amount(subj_0)*amount(subj_1)/(1+amount(subj_2))",
     (), {"activated_by": ["PLCG1", "DGKA"], "inhibited_by": ["PLPP1"]}),
    (("a: PIP2 -> PIP3 by PIK3CA", "b: PIP3 + H2O -> PI34P2 + PI by INPP5D",
      "c: PIP3 + H2O -> PIP2 + PI by PTEN"),
     "PIP2() + H2O() >> PI34P2() + PI() @ k*amount(subj_1)/(1+amount(subj_2))", (),
     {"activated_by": ["INPP5D"], "inhibited_by": ["PTEN"]}),
    # What a way back spends holds the reaction back as it does.
    (("a: PRDX6 + H2O2 -> PRDX6ox + H2O", "b: PRDX6ox + GSH -> PRDX6 + GSSG",
      "c: PRDX6ox -> X by J"),
     "PRDX6() + H2O2() >> X() + H2O() @ k*amount(subj_2)/(1+amount(obj_from_1_1))", (),
     {"activated_by": ["J"], "inhibited_by": ["GSH"]}),
    # One turning the bound form too, beside a step on that alone.
    (("a: AKT binds GRB2", "p: PTEN dephosphorylates AKT at Y159",
      "c: AKT{!GRB2} is phosphorylated at Y159"),
     "AKT(Y159='u', grb2=None) + GRB2(akt=None) >> AKT(Y159='p', grb2=1) % GRB2(akt=1) "
     "@ k/(1+amount(enz_1))", (), {"inhibited_by": ["PTEN"]}),
    # A row holding a molecule another makes back is an input.
    (("a: E2F1 increases MDM2", "b: CDKN2A binds MDM2",
      "c: MDM2{~CDKN2A} ubiquitinates TP53 at K370"),
     "sub(mod_2='off') >> sub(mod_2='on') @ k*amount(subj_0)/(1+amount(members_0_1))", (),
     {"activated_by": ["E2F1"], "inhibited_by": ["CDKN2A"]}),
    # A pool turned round and round feeds the reaction no less.
    (("a: S -> P by E", "b: B -> S by R", "c: A -> B by F", "d: B -> A by G"),
     "S() >> P() @ k*amount(subj_0)*amount(subj_1)", (), "which row 'b' makes: write that row a"),
    (("a: K phosphorylates S at S1", "b: PP dephosphorylates S at S1", "c: S{pS1} -> P by J",
      "d: P -> Q"), "P() >> Q() @ k*amount(enz_0)", (), "which row 'c' makes: write that row a"),
    (("a: EGF binds EGFR", "b: EGFR{!EGF} -> ICD", "c: ICD -> X", "d: CBL decreases EGFR{!EGF}"),
     "ICD() >> X() @ k*amount(members_0_0)", (), "which row 'b' makes: write that row a step"),
    (("a: GLC -> G6P by HK1", "b: G1P -> G6P by PGM1", "c: GLYC -> G1P by PYGL",
      "d: G1P -> GLYC by GYS1"), "GLC() >> G6P() @ k*amount(subj_0)", (),
     "by row 'b', its rows do another way"),
    # Taken back in other amounts, it is taken back at a cost.
    *[((f"a: {first}", f"b: {back} by J"), f"{scheme} @ k/(1+amount(subj_1))", (),
       "taken back by row 'b'.* which changes more") for first, back, scheme in (
        ("S -> P", "P + P -> S", "S() >> P()"), ("S -> P", "P -> S + S", "S() >> P()"),
        ("ATP -> ADP", "ADP + ADP -> ATP", "ATP() >> ADP()"))],
    # What a step makes acts on another product's enzyme: more of one product and less of the other.
    (("p: PIP2 -> DAG + IP3 by PLCG1", "g: DAG -> PA by DGKA", "i: IP3 -> IP4 by ITPKA",
      "f: PA inhibits ITPKA", "r: RHOA activates DGKA"),
     "PIP2() >> PA() + IP4() @ k*amount(subj_4)/(1+amount(subj_3))", (),
     {"modulated_by": ["RHOA"], "inhibited_by": ["PA"]}),
    (("a: S -> P by E", "f: P inhibits E", "j: J activates E"),
     "S() >> P() @ k*amount(subj_2)/(1+amount(subj_1))", (),
     {"activated_by": ["J"], "inhibited_by": ["P"]}),
    (("p: PIP2 -> DAG + IP3 by PLCG1", "g: DAG -> PA + Y by DGKA",
      "i: IP3 -> IP4 by ITPKA{activity:on}", "f: Y inhibits ITPKA", "d: Y is degraded",
      "r: RHOA activates DGKA"),
     "PIP2() >> PA() + IP4() @ k*(1+amount(subj_5))", (), {"modulated_by": ["RHOA"]}),
    # A by-product is no aim, of a reaction making two others too.
    ((*_PIP2, "h: PA -> DAG by PLPP1"),
     "PIP2() + ATP() >> PA() + IP4() + ADP() @ k*amount(subj_1)/(1+amount(subj_3))", (),
     {"activated_by": ["DGKA"], "inhibited_by": ["PLPP1"]}),
    # Turning JAK2 into JAK2X lets go the product it holds, whatever JAK2 marks.
    (("c: JAK2 binds BCL2L1", "s: MTOR phosphorylates BCL2L1{pT702, ~JAK2} at T271",
      "j: JAK2 -> JAK2X by AURKB", "w: JAK2 phosphorylates BCL2L1 at T702",
      "d: PTPN11 dephosphorylates BCL2L1 at T702"),
     "BCL2L1(T271='u', jak2=None) >> BCL2L1(T271='p', jak2=None) "
     "@ k*amount(enz_1)*(1+amount(subj_2))/(1+amount(enz_4))", (),
     {"activated_by": ["MTOR", "AURKB"], "inhibited_by": ["PTPN11"]}),
    # What a step does in a state the scheme leaves out is a competitor's.
    (("a: TAU{~HSP90} binds SHC1", "b: TAU{pS9} binds HSP90"),
     "TAU(shc1=None, hsp90=None, S9='u') + SHC1(tau=None) >> "
     "SHC1(tau=1) % TAU(S9='u', shc1=1, hsp90=None) @ k*(1+amount(members_1_1))", (),
     {"activated_by": ["HSP90"]}),
    (("a: K1 phosphorylates S at S1", "b: K2 phosphorylates S at S2"),
     "S(S1='u', S2='u') >> S(S1='p', S2='u') @ k*amount(enz_0)/(1+amount(enz_1))", (),
     {"activated_by": ["K1"], "inhibited_by": ["K2"]}),
    # Read with a state left out that no row makes otherwise, it is what the reaction makes.
    (("a: K phosphorylates S at S1", "b: L phosphorylates S{pS1} at T2", "f: S{pT2} inhibits K"),
     "sub_0(mod_0='off', mod_1='off') >> sub_0(mod_0='on', mod_1='on') "
     "@ k*amount(enz_0)*amount(enz_1)/(1+amount(subj_2)/Ki)", (),
     {"activated_by": ["K", "L"], "inhibited_by": ["S"]}),
    # A row apart forms it, whether the model keeps its molecule whole or by its sites.
    *[(("a: K phosphorylates S{-pT3} at S1", "g: M phosphorylates S at T3",
        "f: S{pS1, pS2} inhibits K"),
       "sub_0(mod_0='off', T3='u') >> sub_0(mod_0='on', T3='u') "
       "@ k*amount(enz_0)/(1+amount(enz_1))/(1+amount(subj_2)/Ki)",
       ("l: L phosphorylates S at S2", *more),
       {"activated_by": ["K"], "inhibited_by": ["M", "S"]}) for more in (
        (), ("z: S binds Q",))],
    # What a conversion gives back acts beside its subject.
    (("a: S + E -> P + E by K", "x: X activates E"),
     "S() >> P() @ k*amount(subj_0)*amount(subj_1)", (), {"activated_by": ["K", "X"]}),
    (("a: S -> M", "b: M -> P", "c: P + E -> M + E by K"),
     "S() >> P() @ k/(1+amount(obj_from_1_2))", (), {"inhibited_by": ["E"]}),
    # The forms to write, and one flux mode.
    (("a: J phosphorylates A at S1", "b: A{pS1} -> P"), "sub() >> P() @ k*amount(enz)", (),
     r"write that row a step of it, `A\{-pS1\} -> P`"),
    (("a: A -> B + B", "b: B -> C by J"), "A() >> B() + C() + C() @ k", (),
     "the nearest they come is `A -> 2 B`"),
    (("a: B -> A", "b: B -> C + C", "c: B + B -> C", "d: A + A -> B + B"), "B() >> C() @ k", (),
     "write one of `B -> 2 C` and `2 B -> C`"),
    (("a: J phosphorylates KIT at Y703", "b: KIT{-pY703} phosphorylates KIT{pY703} at Y823"),
     "None >> sub_0(mod_0=None, mod_1='on') @ k", (), "makes KIT new with its Y703 left open"),
])
def test_a_chain_answers_as_round_fifty_one_found_it_should(rows, scheme, apart, verdict):
    """Round fifty-one."""
    _answers(rows, scheme, apart, verdict)


_AWAY = "t: M moves from cytoplasm to nucleus"
_PIPS = ("a: PI + ATP -> PI4P + ADP by PI4KA", "b: PI4P + ATP -> PIP2 + ADP by PIP5K1A",
         "p: PIP2 -> PI5P by PIP4P1", "s: PI5P -> PI by SYNJ1")
_GSH = ("j: GCLC increases GSH", "c: GSH + GSH + H2O2 -> GSSG by GPX1")
_CCNE1 = ("a: CDK2 phosphorylates CCNE1 at T380", "p: PP2A dephosphorylates CCNE1 at T380",
          "c: FBXW7 decreases CCNE1{pT380}")
_TKT = "a: R5P + X5P -> S7P + G3P by TKT"
_BACE = "c: APP -> CTF + SAPP by BACE1"
_CASP3 = ("a: PROCASP3 -> CASP3 by CASP8", "b: MYC increases CASP3", "c: XIAP decreases CASP3")
_ANOTHER = "its rows do another way"


@pytest.mark.parametrize("rows, scheme, apart, verdict", [
    # A row of the reaction on another state competes, of a molecule taken twice too.
    (("a: R{~HSP90} binds R{~HSP90}", "b: R{pS9} binds HSP90"),
     "members_0_0(S9='u', r=None) + members_1_0(S9='u', r=None) >> members_0_0(S9='u', r=1) % "
     "members_1_0(S9='u', r=1) @ k*(1+amount(members_1_1))", (), {"activated_by": ["HSP90"]}),
    # An input is the form its row reads, not another of the same name the reaction takes.
    (("s: M{@cytoplasm} + S -> P by E{activity:on}", "u: M{@nucleus} activates E",
      "i: M inhibits E"),
     "M(loc='cytoplasm') + S() >> P() @ k/(1+amount(subj_1))/(1+amount(subj_2))", (_AWAY,),
     {"modulated_by": ["M"]}),
    (("s: M{@cytoplasm} + S -> P by E", "d: M{@nucleus} inhibits E"),
     "M(loc='cytoplasm') + S() >> P() @ k*amount(subj_0)/(1+amount(subj_1))", (_AWAY,),
     {"activated_by": ["E"], "inhibited_by": ["M"]}),
    # Joining an enzyme for good uses it up; binding it does not, as it acts bound or free.
    *[(("s: M{@cytoplasm} + S -> P by E", f"d: M{{@nucleus}} {how}"),
       f"M(loc='cytoplasm') + S() >> P() @ k*amount(subj_0)/(1+amount({read}))", (_AWAY,),
       verdict) for how, read, verdict in (
        ("+ E -> X", "obj_from_0_1", {"activated_by": ["E"], "inhibited_by": ["M"]}),
        ("binds E", "members_0_1", r"no path leads from \['d'\]"))],
    # A loss with no enzyme drives nothing where all it changes is the one thing it uses up...
    *[(("s: S -> P by E", f"d: {loss}"), f"S() >> P() @ k*amount(subj_0){by}", (),
       r"no path leads from \['d'\]") for loss, by in (
        ("E -> X", ""), ("S -> Q", ""), ("S -> Q", "*(1+amount(obj_from_0_1))"), ("P -> X", ""))],
    (("m: M moves from cytoplasm to nucleus", "r: M{@cytoplasm} phosphorylates E at S1"),
     "sub(mod_1='off') >> sub(mod_1='on') @ k/(1+amount(agent))", (),
     r"no path leads from \['m'\]"),
    (("c: M -> N", "d: M is degraded", "r: N phosphorylates A at S1"),
     "sub(mod_2='off') >> sub(mod_2='on') @ k/(1+amount(obj_from_0_0))", (),
     r"no path leads from \['d'\]"),
    (("a: APP -> Z by SYK{@cytoplasm}", "b: SYK moves from cytoplasm to nucleus"),
     "obj_from() >> obj_to() @ k*amount(subj)", (), r"no path leads from \['b'\]"),
    # ...and is driven by what else it takes, or by the row making that one thing.
    *[(("s: S -> P by E", f"d: {loss}"), f"S() >> P() @ k*amount(subj_0)/(1+amount({read}))", (),
       {"activated_by": ["E"], "inhibited_by": [x]}) for loss, read, x in (
        ("E + M -> X", "obj_from_1_1", "M"), ("E + M -> X + Y", "obj_from_1_1", "M"),
        ("S + M -> Q", "obj_from_1_1", "M"), ("P + G -> PG", "obj_from_1_1", "G"))],
    (("a: TF increases R", "d: R is degraded", "p: R increases PROT"),
     "None >> PROT() @ k*amount(subj_0)", (), {"activated_by": ["TF"]}),
    # A row with no enzyme is read by what it takes, though another row's enzyme is read.
    *[(("c: A{-pS1} -> A{pS1}", "k: K phosphorylates A at S2",
        "p: A{pS1, pS2} phosphorylates T at Y1"),
       f"T(Y1='u') >> T(Y1='p') @ k*amount(enz_1){by}", (), verdict) for by, verdict in (
        ("", "A{-pS1}, an input of it, is read nowhere"),
        ("*amount(obj_from)", {"activated_by": ["A", "K"]}))],
    # What a molecule uses up of itself tells nothing against it, whichever way it is turned.
    (("k: K phosphorylates S at S1", "u: F decreases S"),
     "S(S1='u') >> S(S1='p') @ k*amount(enz_0)*(1+amount(obj_1))/(1+amount(subj_1))", (),
     {"activated_by": ["K"], "inhibited_by": ["F"]}),
    (("s: S -> P by K{~F}", "d: F + K -> K{!F}"),
     "S() >> P() @ k*amount(subj_0)/(1+amount(obj_from_0_1))", (),
     {"activated_by": ["K"], "inhibited_by": ["F"]}),
    (("s: S -> P by K", "d: F + K -> FK", "u: FK -> F + K"),
     "S() >> P() @ k*amount(subj_0)/(1+amount(obj_from_0_1))", (),
     {"activated_by": ["K"], "inhibited_by": ["F"]}),
    # A form a way back alone makes.
    (("p: K phosphorylates S at S1", "b: F + S{pS1} -> FS", "c: FS -> F + S{-pS1}"),
     "S(S1='u') >> S(S1='p') @ k*amount(enz)/(1+amount(obj_from_0_2))", (),
     {"activated_by": ["K"], "inhibited_by": ["FS"]}),
    # A row making what the reaction takes is refused beside one that may, in any order.
    *[(tuple(_CASP3[i] for i in at), "CASP3() >> None @ k*(1+amount(subj_{}))*(1+amount(subj_{}))"
       .format(at.index(0), at.index(1)), (), "takes `CASP3`, which row 'a' makes")
      for at in ((0, 1, 2), (1, 0, 2), (2, 1, 0))],
    # A homodimer is two molecules, as any dimer is.
    *[((f"a: EGFR binds {other}", f"b: SRC phosphorylates EGFR{{!{other}}} at Y1068",
        "p: PTPN1 dephosphorylates EGFR at Y1068"),
       "EGFR(Y1068='u') >> EGFR(Y1068='p') @ k*amount(members_1_0)/(1+amount(enz_2))", (),
       {"inhibited_by": ["PTPN1"]}) for other in ("EGFR", "ERBB2")],
    # A way back balances what its rows hand each other, whatever else they spend and give off.
    (_PIPS, "PI() + ATP() + ATP() >> PIP2() + ADP() + ADP() @ k/(1+amount(subj_2))", (),
     {"inhibited_by": ["PIP4P1"]}),
    ((*_GSH, "a: GSSG + PSH -> PSSG + GSH by GLRX"),
     "H2O2() >> GSSG() @ k/(1+amount(subj_2))/(1+amount(obj_from_1_2))", (),
     {"inhibited_by": ["GLRX", "PSH"]}),
    ((*_GSH, "a: GSSG + GLRX -> GLRXSSG", "d: GLRXSSG + PSH -> PSSG + GSH + GLRX"),
     "H2O2() >> GSSG() @ k/(1+amount(obj_from_1_2))/(1+amount(obj_from_1_3))", (),
     {"inhibited_by": ["GLRX", "PSH"]}),
    # Degrading the product slows it, before what it would have turned back.
    (_CCNE1, "CCNE1(T380='u') >> CCNE1(T380='p') @ k/(1+amount(subj_2))/(1+amount(enz_1))", (),
     {"inhibited_by": ["PP2A", "FBXW7"]}),
    (("m: MYC increases CCNE1", *_CCNE1),
     "None >> CCNE1(T380='p') @ k/(1+amount(subj_3))/(1+amount(enz_2))", (),
     {"inhibited_by": ["PP2A", "FBXW7"]}),
    # A row feeding a step of what the reaction takes speeds it; one making a product itself is
    # another way.
    *[((_TKT, "b: G3P -> DHAP by TPI1", f"c: X5P{more} -> G3P + ACP by XFP"),
       "R5P() + X5P() >> S7P() + DHAP() @ k*amount(subj_0)*(1+amount(subj_2))", (),
       {"activated_by": ["TKT", "XFP"]}) for more in ("", " + PI")],
    *[((*([a, b][::way]), "z: I -> P by K"),
       "M() >> Q(S1='p') + P() @ k*(amount(subj_0)+amount(subj_1))", (),
       {"activated_by": ["E", "F"][::way]}) for way in (1, -1) for a, b in [
           ("a: M -> I + Q{pS1} by E", "b: M -> I + Q by F")]],
    # Joining some of what the reaction makes into what it takes is a step back in part.
    *[(rows, f"XY() >> W() + X() @ k*amount(subj_{u})/(1+amount(subj_{f}))", (),
       {"activated_by": ["U"], "inhibited_by": ["F"]}) for rows, u, f in (
        (("b: X + Y -> XY by F", "d: XY -> W + X by U"), 1, 0),
        (("d: XY -> W + X by U", "b: X + Y -> XY by F"), 0, 1))],
    # Not where it gives something off, takes all the reaction makes, or feeds it.
    *[((f"b: {back} by F", f"d: {on} by U"), "{} @ k*amount(subj_1)/(1+amount(subj_0))".format(
        " >> ".join(" + ".join(f"{x}()" for x in side.split(" + ")) for side in on.split(" -> "))),
       (), "taken back by row 'b'") for back, on in (
        ("X + Y + ATP -> XY + ADP", "XY -> W + X"), ("G3P + DHAP -> FBP", "FBP -> G3P"),
        ("ADP + PI -> ATP", "ATP + GLC -> ADP + G6P"),
        ("D + ADP -> A + ATP", "A + ATP -> C + ADP"))],
    (("b: MYC increases APP", _BACE, "a: APP -> SAPP by ADAM10"),
     "None >> CTF() + SAPP() @ k/(1+amount(subj_2))", (), _ANOTHER),
    (("b: MYC increases APP", _BACE, "a: APP + ADAM10 -> APPA", "d: APPA -> SAPP + ADAM10"),
     "None >> CTF() + SAPP() @ k/(1+amount(obj_from_1_2))", (), _ANOTHER),
    (("a: GLC + ATP -> G6P + ADP by HK1", "b: G6P -> F6P by GPI",
      "c: F6P + ATP -> FBP + ADP by PFKL"),
     "GLC() + F6P() + ATP() + ATP() >> FBP() + ADP() + ADP() @ k", (),
     r"the nearest they come is `GLC \+ 2 ATP -> 2 ADP \+ FBP`"),
    # What a row takes is written once, a partner with what holds it.
    (("a: APP{!APBB1} -> CTF + APBB1 by BACE1", "b: CTF -> AICD by PSEN1"),
     "CTF() >> AICD() @ k*amount(subj_1)", ("g: APBB1 binds APP",),
     r"write that row a step of it, `APBB1\{!APP\} -> APBB1\{~APP\} \+ AICD`, or bind it apart$"),
    # Becoming another molecule frees what held it, as a conversion does.
    *[(("p: K phosphorylates C at S1", f"a: C{{pS1}} {turns} D", "b: C binds J",
        "c: S -> P by J{~C}"), "S() >> P() @ k*amount(enz_0)", (), {"activated_by": ["K"]})
      for turns in ("->", "becomes")],
    # A row reads its partner in the state it writes, whether it degrades, converts or marks.
    *[(("w: AKT1 phosphorylates GSK3B{!AXIN1} at S9", f"g: {row}", "c: NTP -> MYC by CTNNB1"),
       "NTP() >> MYC() @ k*amount(enz_0)", ("x: AXIN1 binds GSK3B",), {"activated_by": ["AKT1"]})
      for row in ("AXIN1{!GSK3B{-pS9}} decreases CTNNB1",
                  "CTNNB1 -> CTNNB1x by AXIN1{!GSK3B{-pS9}}")],
    # A form never there makes nothing (NADH the by-product, whatever row a does to S{ubK3}).
    (("a: S{-acK9} -> S{acK9} by K", "b: S{acK9, -ubK3} + NAD -> S{acK9, ubK3} + NADH by J",
      "c: S{acK9, ubK3} -> S{acK9, -ubK3} by PP"),
     "S(K9='n', K3='n') + NAD() >> S(K9='y', K3='y') + NADH() "
     "@ k*amount(subj_1)/(1+amount(subj_2))", (), {"activated_by": ["J"], "inhibited_by": ["PP"]}),
    # A step drives the reaction, whatever of its products it uses up.
    (("a: OAA + ACCOA -> CIT by CS", "b: CIT -> SUC + GLX by ACEA",
      "c: GLX + ACCOA -> MAL by GLCB", "d: MAL -> OAA by MDH1", "e: SUC -> OAA by SDHA"),
     "ACCOA() + ACCOA() >> OAA() @ k*amount(subj_0)*amount(subj_4)", (),
     {"activated_by": ["CS", "SDHA"]}),
    (("a: GLYCEROL + ATP -> BPG + ADP by GK", "b: BPG + ADP -> PEP + ATP by PGK1",
      "c: PEP + ADP -> PYR + ATP by PKM", "d: BPG activates PKM"),
     "GLYCEROL() + ADP() >> PYR() + ATP() @ k*amount(subj_0)*(1+amount(subj_1))", (),
     {"activated_by": ["GK", "PGK1"]}),
    # A way back on what is bound, or on a form the next step takes as it does any.
    (("a: AKT1 phosphorylates BAD at S136", "b: PPP2CA dephosphorylates BAD{!YWHAZ} at S136"),
     "BAD(S136='u') >> BAD(S136='p') @ k*amount(enz_0)/(1+amount(enz_1))", ("y: YWHAZ binds BAD",),
     {"activated_by": ["AKT1"], "inhibited_by": ["PPP2CA"]}),
    (("a: SRC phosphorylates STAT3 at Y705", "b: STAT3 moves from cytoplasm to nucleus",
      "d: PTPN11 dephosphorylates STAT3{@cytoplasm} at Y705"),
     "STAT3(loc='cytoplasm', Y705='u') >> STAT3(loc='nucleus', Y705='p') "
     "@ k*amount(enz_0)/(1+amount(enz_2))", (),
     {"activated_by": ["SRC"], "inhibited_by": ["PTPN11"]}),
    # An enzyme using the product up works against it, and what slows that enzyme for it; a loss
    # of it alone with no enzyme, or of what comes of the product, leads nowhere.
    *[(("a: A -> B by E", "b: B -> C by F", "x: X inhibits F"),
       f"A() >> B() @ k*amount(subj_0)*(1+amount(subj_2)){by}", (),
       {"activated_by": ["E", "X"], **f})
      for by, f in (("", {}), ("/(1+amount(subj_1))", {"inhibited_by": ["F"]}))],
    (("a: CDK2 phosphorylates CCNE1 at T380", "c: FBXW7 decreases CCNE1{pT380}"),
     "CCNE1(T380='u') >> CCNE1(T380='p') @ k*amount(enz)/(1+amount(subj))", (),
     {"activated_by": ["CDK2"], "inhibited_by": ["FBXW7"]}),
    *[(("a: A -> B by E", loss), "A() >> B() @ k*amount(subj_0)", (), r"no path leads from \['b'\]")
      for loss in ("b: B -> C", "b: B is degraded", "b: B moves from cytoplasm to nucleus")],
    # Marking a product the scheme writes unmarked uses it up, in states as in names.
    (("x: X -> B by E", "a: K phosphorylates B at S1"),
     "X() >> B(S1='u') @ k*amount(subj)/(1+amount(enz))", (),
     {"activated_by": ["E"], "inhibited_by": ["K"]}),
    (("x: X -> B by E", "a: B -> Bp by K"),
     "X() >> B() @ k*amount(subj_0)/(1+amount(subj_1))", (),
     {"activated_by": ["E"], "inhibited_by": ["K"]}),
    (("a: A -> B by E", "b: B -> C by F", "c: C -> D by G"),
     "A() >> B() @ k*amount(subj_0)/(1+amount(subj_1))/(1+amount(subj_2))", (),
     r"no path leads from \['c'\]"),
    # One turn of the rows, and no more of a complex's members than drive it.
    (("a: A -> B by E", "b: B -> C by F"), "A() + A() >> C() + C() @ k*amount(subj_0)", (),
     "is several turns of its rows: write `A -> C`"),
    (("a: CUL1 binds SKP1 binds SKP2", "b: SKP2{!SKP1} ubiquitinates CDKN1B at K134"),
     "sub(mod_1='off') >> sub(mod_1='on') @ k*amount(members_1_0)/(1+amount(members_0_0))", (),
     "reads CUL1, which drives its reaction by none of its rows"),
    # A step speeds the reaction, whatever what it uses up activates.
    (("g: PC -> PA by PLD1", "a: PA -> DAG by LPIN1", "b: PC -> DAG by PLCG1",
      "f: PA activates PLCG1"),
     "PC() >> DAG() @ k*(1+amount(subj_0))*(1+amount(subj_2))*(1+amount(subj_1))", (),
     {"activated_by": ["PLD1", "LPIN1", "PLCG1"]}),
    # P uses the product up, or, of what is not marked, only makes an enzyme of it.
    *[(("a: J phosphorylates B at S1", f"b: {of} -> A by P", "d: A phosphorylates B at S1"),
       f"B(S1='u') >> B(S1='p') @ k*(1+amount(enz_0)){law}", (),
       {"activated_by": ["J"], kind: ["P"]}) for of, law, kind in (
        ("B", "/(1+amount(subj_1))", "inhibited_by"),
        ("B{-pS1}", "*(1+amount(subj_1))", "modulated_by"))],
    (("a: A -> K + B", "b: A + B -> A{!B}", "c: B binds D"), "A(b=None) + D(b=None) >> "
     "K() + B(a=None, d=1) % D(b=1) @ k*(1+amount(obj_from_0))", (),
     "row 'b' folds into its rate .* B, an input of it, is read nowhere"),
    # Whichever step's enzyme the rate reads, the way back is read too.
    *[(("a: GLC -> G6P by HK1", "p: G6P -> GLC by G6PC", "b: G6P -> F6P by GPI",
        "c: F6P -> FBP by PFKL"), f"GLC() >> FBP() @ k*amount(subj_{i})", (),
       "G6PC, an input of it, is read nowhere") for i in (0, 2, 3)],
    # Undoing the binding of what a carrier takes to its end slows that, whatever other way there
    # it gives more; what takes the complex on speeds it.
    *[((*before, "b: CDKN1B + SKP2 -> CS by CKS1B", "d: CS -> CDKN1B + SKP2 by USP1",
        "c: CS -> SKP2 by PSMD1"), f"CDKN1B() >> None @ {rate}", (),
       {"activated_by": [*more, "CKS1B", "PSMD1"], "inhibited_by": ["USP1"]})
      for before, more, rate in (
          ((), (), "k*amount(subj_0)*amount(subj_2)/(1+amount(subj_1))"),
          (("a: MDM2 decreases CDKN1B",), ("MDM2",),
           "k*(amount(subj_0)+amount(subj_1)*amount(subj_3)/(1+amount(subj_2)))"))],
    # A carrier the branch gives back too is no other way to it.
    (("a: CDKN1B + SKP2 -> CS by CKS1B", "d: CS -> SKP2 by PSMD1",
      "c: CS -> CDKN1Bx + SKP2 by USP1"),
     "CDKN1B() >> None @ k*amount(subj_0)*amount(subj_1)/(1+amount(subj_2))", (),
     {"activated_by": ["CKS1B", "PSMD1"]}),
    (("b: X{~Y} + Y{pS1, ~X} -> X{!Y{pS1}} by J", "c: X{!Y{pS1}} -> Y{pS1, ~X} by E",
      "d: Y{pS1, ~X} -> W"), "X(y=None) >> None @ k*amount(subj_0)*amount(subj_1)", (),
     r"Y\{pS1, ~X\}, an input of it, is read nowhere: read it by its role \(`obj_from_0_2`\)"),
    # One claim in two spellings: turning a new molecule off.
    (("a: TP53 increases CASP3", "b: PARP1 -> PARP1c by CASP3",
      "d: CASP3{activity:on} -> CASP3{activity:off} by XIAP"),
     "PARP1() >> PARP1c() @ k*amount(subj_0)/(1+amount(subj_2))", (),
     {"activated_by": ["TP53"], "inhibited_by": ["XIAP"]}),
    # A degradation frees what it finds bound, a conversion takes all it writes.
    (("b: BTRC binds BAD", "c: TNF decreases BAD{!BTRC}"),
     "members_0_0(bad=None) + members_1_0(btrc=None) >> "
     "members_0_0(bad=1) % members_1_0(btrc=1) @ k/(1+amount(subj_1))", (),
     {"inhibited_by": ["TNF"]}),
    (("b: BTRC binds BAD", "c: BAD{!BTRC} -> nothing by TNF"),
     "members_0_0(bad=None) + members_1_0(btrc=None) >> "
     "members_0_0(bad=1) % members_1_0(btrc=1) @ k/(1+amount(subj_1))", (),
     {"inhibited_by": ["TNF"]}),
    # The scheme's molecule and what its rows write of it.
    (("a: K phosphorylates S at S1", "b: J phosphorylates S{pS1} at S2"),
     "S(S1='u', S2='u', T9='u') >> S(S1='p', S2='p', T9='u') @ k*amount(enz_0)",
     ("t: L phosphorylates S at T9",), "`S` writes `T9`, which no row of its binding writes of S"),
])
def test_a_chain_answers_as_round_fifty_two_found_it_should(rows, scheme, apart, verdict):
    """Round fifty-two."""
    _answers(rows, scheme, apart, verdict)


_FOXO = [f"k{i}: {k} phosphorylates FOXO3 at {s}" for i, (k, s) in enumerate((
    ("AKT1", "T32"), ("SGK1", "S253"), ("CDK2", "S315")), 1)]


@pytest.mark.parametrize("rows, scheme, apart, verdict", [
    # Undoing steps works against the reaction, whatever else that leaves for another of them;
    # running some on and others back tells nothing.
    ((*_FOXO, "p: PPP2CA dephosphorylates FOXO3 at T32", "b: FOXO3{pT32, pS253, pS315} -> X"),
     "FOXO3(T32='u', S253='u', S315='u') >> X() @ k*amount(enz_0)/(1+amount(enz_3))", (),
     {"activated_by": ["AKT1"], "inhibited_by": ["PPP2CA"]}),
    *[(("g: GLY3P -> DHAP by GPD1", "k: GLA -> G3P by TKFC", "a: DHAP + G3P -> FBP by ALDOA",
        f"j: {turn} by TPI1"), "GLY3P() + GLA() >> FBP() @ k*(1+amount(subj_3))", (),
       {"modulated_by": ["TPI1"]}) for turn in ("DHAP -> G3P", "G3P -> DHAP")],
    (("a: ADP + ADP -> ATP + AMP by AK1", "l: AMP -> ADP by CMPK1", "c: ADP -> AMP by CD39"),
     "ADP() >> ATP() @ k/(1+amount(subj_2))", (), {"inhibited_by": ["CD39"]}),
    # What a molecule uses up of itself tells nothing, wherever that leads.
    (("a: PIP2 + ATP -> PIP3 + ADP by PIK3CA", "b: PIK3R1{~PIP3} inhibits PIK3CA",
      "c: PIK3R1 binds PIP3"), "PIP2() + ATP() >> PIP3() + ADP() "
     "@ k*(1+amount(members_1_2))/(1+amount(members_0_2))", (),
     {"activated_by": ["PIP3"], "inhibited_by": ["PIK3R1"]}),
    # A partner a conversion lets go is not made new, so in either activity.
    (("a: PRKAR2A{!PRKACA} -> PRKAR2A + PRKACA by CAMP", "b: PKIA inhibits PRKACA",
      "z: PRKACA binds PRKAR2A", "c: PRKACA{~PRKAR2A} phosphorylates CREB1 at S133"),
     "CREB1(S133='u') >> CREB1(S133='p') @ k*amount(subj_0)/(1+amount(subj_1))"
     "/(1+amount(members_1_2))", (),
     {"modulated_by": ["CAMP"], "inhibited_by": ["PRKAR2A", "PKIA"]}),
    # A partner goes along with what the scheme names, not that with its partner.
    (("a: SMURF1 decreases RHOA", "b: RHOA binds ARHGDIA", "c: CUL3 decreases ARHGDIA",
      "d: RHOA{~ARHGDIA} inhibits SMURF1"), "RHOA() >> None @ k*amount(obj_3)*(1+amount("
     "members_1_1))/(1+amount(subj_2))", (),
     {"activated_by": ["SMURF1", "ARHGDIA"], "inhibited_by": ["CUL3"]}),
    # A mark on what a step takes marked or not changes nothing, cleared as written.
    *[(("a: CDC34 + SIC1 -> CS", "b: CS -> CDC34 + SIC1X", f"c: PPP1CA {turns} CS at S1"),
       "SIC1() >> SIC1X() @ k*(1+amount(enz))", (), r"no path leads from \['c'\]")
      for turns in ("dephosphorylates", "phosphorylates")],
    # An enzyme a step gives back is the one another row uses up, in either spelling.
    *[((step, "b: P -> E by F"), f"S() >> P() @ k/(1+amount({f}))", ("f: J increases E",),
       {"inhibited_by": ["F"]}) for step, f in (
        ("a: S -> P by E", "subj_1"), ("a: S + E -> P + E", "subj"))],
    (("a: SRC{-pY530} phosphorylates PTK2 at Y576", "d: CSK{!SRC} phosphorylates SRC at Y530"),
     "PTK2(Y576='u') >> PTK2(Y576='p') @ k/(1+amount(enz_1))", ("b: CSK binds SRC",),
     {"inhibited_by": ["CSK"]}),
    # A loss of the product drives nothing, whatever else uses that up, but what it feeds.
    *[(("s: S -> P by E", "d: P -> X", drain), f"S() >> P() @ k*amount({e})/(1+amount({m}))", (),
       r"no path leads from \['d'\]") for drain, e, m in (
        ("c: P -> Y by L", "subj_0", "subj_2"), ("c: P + G -> PG", "subj", "obj_from_1_2"))],
    (("a: A -> D", "b: E phosphorylates A at S1"), "A(S1='u') >> A(S1='p') @ k*amount(enz)", (),
     r"no path leads from \['a'\]"),
    *[((f"s: S -> P by {of}", pair), "S() >> P() @ k*amount(subj)", (),
       r"no path leads from \['e'\]") for of, pair in (
        ("E{~E}", "e: E binds E"), ("E", "e: S binds S"), ("E", "e: P binds P"))],
    *[((f"s: S -> P by {of}", pair), "S() >> P() @ k*amount(subj_0)", (),
       r"no path leads from \['e'\]") for of, pair in (
        ("E{~E}", "e: E + E -> E{!E}"), ("E", "e: E + E -> EE"), ("E", "e: S + S -> SS"))],
    (("b: E binds E", "p: E{~E} phosphorylates S at S1"),
     "S(S1='u') >> S(S1='p') @ k*amount(members_0_0)", (), r"no path leads from \['b'\]"),
    (("e: TF increases P", "a: P -> X", "b: X -> P by K"),
     "None >> P() @ k*amount(subj_0)*(1+amount(subj_2))", (), {"activated_by": ["TF", "K"]}),
    (("a: S -> P by F{-pY1}", "d: E{!F} transphosphorylates at Y1"), "S() >> P() @ k", (),
     r"E\{!F\}, an input of it, is read nowhere"),
    # Each row that works on the reaction itself is read, no other standing for it.
    *[(("a: S -> P by E", "c: P -> Q by M", "d: P -> W by N"),
       f"S() >> P() @ k/(1+amount(subj_{i}))", (), f"{other}, an input of it, is read nowhere")
      for i, other in ((1, "N"), (2, "M"))],
    (("a: CDK1 phosphorylates CDC25C at S216", "c: PPP2CA dephosphorylates CDC25C at S216",
      "d: SMURF1 decreases CDC25C{pS216}"),
     "CDC25C(S216='u') >> CDC25C(S216='p') @ k/(1+amount(enz_1))", (),
     "SMURF1, an input of it, is read nowhere"),
    (("x: X binds E", "a: S -> P by E{!X}", "d: E -> W by M"),
     "S() >> P() @ k*amount(members_0_0)", (), "M, an input of it, is read nowhere"),
    # What goes round is what a loop cannot start without: no water, nor what is made with it.
    (("a: GLC + ATP -> G6P + ADP by HK1", "b: G6P -> F6P by GPI", "d: G6P + H2O -> GLC + PI by "
      "G6PC"), "GLC() + ATP() >> F6P() + ADP() @ k*amount(subj_0)", (),
     "G6PC, an input of it, is read nowhere"),
    *[(("a: LAC{0} -> PYR{1} by LDHB".format(*of), "b: PYR{1} -> ALA{0} by GPT".format(*of),
        "d: PYR -> ACCOA"), "LAC() >> ALA() @ k*amount(subj_0)", (), {"activated_by": ["LDHB"]})
      for of in (("", ""), (" + NAD", " + NADH"))],
    (("e: TF increases TP53", "a: MDM2 + TP53 -> TM", "b: TM -> MDM2"),
     "None >> TP53() @ k*amount(subj)", (),
     r"MDM2, an input of it, is read nowhere: read it by its role \(`obj_from_0_1`"),
    # Two loops one thing joins are not one, and what becomes of a product ends no way back.
    (("a: X + E -> EX", "b: EX -> E + Y", "c: Y + F -> G + Z", "d: G -> F"), "X() >> Y() @ k", (),
     "F, an input of it, is read nowhere"),
    (("k: ERK + ATP -> ERKP + ADP by MEK", "r: ERKP -> ERK", "x: ADP -> X by CK"),
     "ERK() + ATP() >> ERKP() + ADP() @ k*amount(subj_0)/(1+amount(subj_2))", (),
     {"activated_by": ["MEK"], "inhibited_by": ["CK"]}),
    # Two loops of one row each way are not one of four.
    (("k: MEK phosphorylates ERK at T185", "p: ERK{pT185} -> ERK{-pT185}",
      "q: JAK phosphorylates ERK{pT185} at Y187", "r: ERK{pY187} -> ERK{-pY187}",
      "z: ERK{pY187} inhibits E", "e: ERK{pT185} -> X by E"),
     "ERK(T185='u', Y187='u') >> X() @ k*amount(enz_0)", (), {"activated_by": ["MEK"]}),
    # Doing none of what a reaction making nothing does is no other way to it, in any spelling.
    *[((*step, "b: A + B -> D + C", "c: A + A -> nothing"),
       f"C() + C() >> None @ k/(1+amount(obj_from_1_{i}))", (), {"inhibited_by": ["B"]})
      for i, step in ((1, ("a: C -> A by J",)), (2, ("a: C + J -> JC", "d: JC -> J + A")))],
    # A form the scheme leaves open is taken free, as where it says so.
    *[(("a: A -> K + B", "b: A + B -> A{!B}", "c: B binds D"), f"A({free}) + D(b=None) >> "
       f"K() + B({bound}d=1) % D(b=1) @ k*(1+amount(obj_from_0))", (), refusal)
      for free, bound, refusal in (("", "", r"no path leads from \['b'\]"),
                                   ("b=None", "a=None, ", "B, an input of it, is read nowhere"))],
])
def test_a_chain_answers_as_round_fifty_four_found_it_should(rows, scheme, apart, verdict):
    """Round fifty-four."""
    _answers(rows, scheme, apart, verdict)


@pytest.mark.parametrize("rows, scheme, apart, verdict", [
    # A path tells what all its rows change between them of what the reaction makes, the product's
    # own feedback too, whatever way back is beside it.
    (("a: JAK2 phosphorylates STAT3 at Y705", "b: STAT3{pY705} moves from cytoplasm to nucleus",
      "e: STAT3{@nucleus} increases SOCS3", "d: SOCS3 inhibits JAK2",
      "c: PTPN2 dephosphorylates STAT3 at Y705"),
     "STAT3(loc='cytoplasm', Y705='u') >> STAT3(loc='nucleus', Y705='p') @ k*amount(enz_0)"
     "/(1+amount(subj_2))/(1+amount(enz_4))", ("m: STAT3 moves from cytoplasm to nucleus",),
     {"activated_by": ["JAK2"], "inhibited_by": ["STAT3", "PTPN2"]}),
    (("a: MAP2K1 phosphorylates MAPK1 at T185", "b: MAPK1{pT185} increases DUSP6",
      "c: DUSP6 dephosphorylates MAPK1 at T185"),
     "MAPK1(T185='u') >> MAPK1(T185='p') @ k*amount(enz_0)/(1+amount(subj_1))", (),
     {"activated_by": ["MAP2K1"], "inhibited_by": ["MAPK1"]}),
    (("a: GLC -> G6P by HK1", "b: G6P inhibits HK1", "c: G6P -> GLC by G6PC"),
     "GLC() >> G6P() @ k*amount(subj_0)/(1+amount(subj_1))/(1+amount(subj_2))", (),
     {"activated_by": ["HK1"], "inhibited_by": ["G6P", "G6PC"]}),
    # What slows a way back over several steps works for the reaction, what speeds it against it.
    (("a: MAP2K1 phosphorylates ERK at T185", "b: MAP2K1 phosphorylates ERK{pT185} at Y187",
      "c: ERK{pT185, pY187} -> ERK{-pT185, -pY187} by DUSP6", "d: BCI inhibits DUSP6"),
     "ERK(T185='u', Y187='u') >> ERK(T185='p', Y187='p') @ k*amount(enz_0)*(1+amount(subj_3))", (),
     {"activated_by": ["MAP2K1", "BCI"]}),
    (("a: S -> I by K", "b: I -> P by J", "c: P -> S by X", "d: F inhibits X"),
     "S() >> P() @ k*(1+amount(subj_3))", (), {"activated_by": ["F"]}),
    # Turning what a step takes into what it takes alike is no gain, in either spelling.
    *[(("i: CTNNB1 -> CTNX by CREBBP", "j: BTRC decreases CTNNB1{pS33}",
        "l: GSK3B phosphorylates CTNNB1 at S33"), f"CTNNB1({site}) >> CTNX() @ k*amount(subj_0)"
       "/(1+amount(enz)*amount(subj_1))", (),
       {"activated_by": ["CREBBP"], "inhibited_by": ["BTRC", "GSK3B"]})
      for site in ("", "S33='u'")],
    *[(("h: S{-pS1} -> P by K1", other, "y: J phosphorylates S at S1"),
       "S(S1='u') >> P() @ k*(amount(subj_0)/(1+amount(enz))+amount(subj_1))", (),
       {"activated_by": ["K1", "K2"], "inhibited_by": ["J"]})
      for other in ("i: S -> P by K2", "i: S + G -> P + B by K2")],
    # A drain of what another way gives off beside it is on no path to the reaction.
    (("j: AKG -> GLU by GLUD1", "i: AKG + ALA -> GLU + PYR by GPT", "h: PYR -> LAC by LDHA"),
     "AKG() >> GLU() @ k*(amount(subj_0)+amount(subj_1)*amount(subj_2))", (),
     r"no path leads from \['h'\]"),
    # A row on a form the reaction never meets drives it by none it does.
    *[((*rows, "l: COP1 decreases TP53{pS15}"), "TP53(S15='u', S20='u') >> TP53(S15='u', S20='p') "
       "@ k*amount(enz_0)", (), r"no path leads from \['l'\]") for rows in (
        ("h: CHEK2 phosphorylates TP53{-pS15} at S20", "j: MDM2 decreases TP53"),
        ("h: CHEK2 phosphorylates TP53{-pS15} at S20",))],
    # What only its rows make is there from no start, whatever loop is among them.
    *[(("u: SLC1A5 increases GLU", *way, "l: ICT -> AKG by IDH3A"),
       f"ICT() >> AKG() @ k*(amount(subj_0)*{by}+amount(subj_{len(way) + 1}))", (),
       {"activated_by": ["SLC1A5", *kinds, "IDH3A"]}) for by, kinds, way in (
        ("amount(subj_1)", ["GLUD1"], ("j: GLU -> AKG by GLUD1",)),
        ("amount(obj_from_1_1)", ["GLUD1"], ("j: GLU + GLUD1 -> EG", "o: EG -> AKG + GLUD1")),
        ("amount(subj_1)*amount(subj_2)", ["GLUD1", "NDUFS1"], (
            "j: GLU + NAD -> AKG + NADH by GLUD1", "o: NADH -> NAD by NDUFS1")))],
    (("u: MVK increases CHOL", "s: CHOL + SOAT1 -> CS", "t: CS -> CE + SOAT1",
      "n: CE -> CHOL by NCEH1", "c: CHOL -> OHC by CYP27A1"), "None >> OHC() @ k*amount(subj_0)"
     "*amount(subj_3)*amount(subj_4)/(1+amount(obj_from_1_1))", (),
     {"activated_by": ["MVK", "NCEH1", "CYP27A1"], "inhibited_by": ["SOAT1"]}),
    # A part of a turn, however it rounds.
    (("a: A + A -> D by E", "d: D -> B + B by F"), "A() >> B() @ k", (), {}),
    (("a: A + A -> B by E", "b: B + B + B -> C + C by F"), "A() + A() + A() >> C() @ k", (), {}),
    # An intermediate, held by what goes round or not, is read as any other molecule.
    *[(rows, scheme, (), {"activated_by": [x]}) for x, rows, scheme in (
        ("I", ("a: S -> I by F", "b: E + I -> EI", "c: EI -> E + P"),
         "S() >> P() @ k*amount(obj_to_0)"),
        ("MAL", ("a: OAA + NADH -> MAL + NAD by MDH1", "b: MAL + NAD -> OAAM + NADH by MDH2"),
         "OAA() >> OAAM() @ k*amount(obj_from_0_1)"))],
    # Read, it is an input as any other.
    (("a: S -> I", "b: I -> P", "d: M decreases I"),
     "S() >> P() @ k*amount(obj_from_1)/(1+amount(subj))", ("e: TF increases I",),
     {"activated_by": ["I"], "inhibited_by": ["M"]}),
    # A row using up what a step's own substrate or enzyme is, in one name.
    *[(("a: F decreases E", f"b: E -> A by {by}"), "E() >> A() @ k/(1+amount(subj_0))", (),
       {"inhibited_by": ["F"]}) for by in "EK"],
    # A drain is read beside what gives its partner to another row.
    *[(("a: S -> P", drain, "e: P binds N"), "S() >> P(n=None) @ k/(1+amount(members_1_2))", (),
       "row 'd' .*M, an input of it, is read nowhere")
      for drain in ("d: P + M -> W", "d: P -> W by M")],
    # What binds or marks the product takes none of it away, where the scheme does not ask for it
    # free or unmarked...
    *[((f"a: {made}", f"e: {row}", *more), f"{'S()' if made[0] == 'S' else 'None'} >> P() @ "
       f"k/(1+amount({read}))", (), r"no path leads from \['e'\]")
      for row, read, form in (("P binds N", "members_1_1", "~N"),
                              ("N phosphorylates P at S1", "enz", "-pS1"))
      for made in ("S -> P", f"S -> P{{{form}}}", "TF increases P")
      for more in ((), ("d: P + M -> W",), ("d: P -> S by K",))],
    *[((f"a: S -> P{{{form}}}", f"e: {row}"), f"S() >> {made} @ k/(1+amount({read}))", (),
       {"inhibited_by": ["N"]}) for row, read, form, site in (
        ("P binds N", "members_1_1", "~N", "n=None"),
        ("N phosphorylates P at S1", "enz", "-pS1", "S1='u'"))
      for made in (f"P({site})", "obj_to()" if read == "enz" else "obj_to_0()")],
    # ...and keeps it from a drain that takes it free alone, or gives it to one that takes it bound.
    *[(("a: S -> P", f"d: P{{{form}}} + M -> W", "e: P binds N"), f"S() >> P() @ k*{n}"
       "/(1+amount(obj_from_1_1))", (), {**signs, "inhibited_by": [*less, "M"]})
      for form, n, signs, less in (
        ("~N", "(1+amount(members_1_2))", {"activated_by": ["N"]}, ()),
        ("!N", "1/(1+amount(members_1_2))", {}, ("N",)))],
    # A product made of something else is another way to it, marked or bound too.
    *[(("a: S -> P by E", f"l: {made} by F"), "S() >> P() @ k*amount(subj_0)/(1+amount(subj_1))",
       (), f"by row 'l', {_ANOTHER}")
      for made in ("X -> P", "X -> P{pS1}", "X + N -> P{!N}")],
    *[(("g: G3P + NAD -> BPG + NADH by GAPDH", f"l: X + NADH -> {mal} + NAD by LDH",
        "m: OAA + NADH -> MAL + NAD by MDH1"),
       "G3P() + OAA() >> BPG() + MAL() @ k*amount(subj_0)/(1+amount(subj_1))", (),
       f"by row 'l', {_ANOTHER}") for mal in ("MAL", "MAL{pS1}")],
    # What a row needs unread, whichever of two comes first.
    *[((*rows,), "F() >> D() @ k", (), "row '[ij]' .*[BC], an input of it, is read nowhere")
      for rows in permutations(("h: F -> D", "i: C -> B", "j: B + F -> C + C"))],
    # What a row lets go is named.
    (("s: NFKB{~IKB} moves from cytoplasm to nucleus", "b: IKK phosphorylates IKB{!NFKB} at S32",
      "d: BTRC decreases IKB{pS32}"), "NFKB(loc='cytoplasm', ikb=None) >> NFKB(loc='nucleus', "
     "ikb=None) @ k*amount(enz)*amount(subj)", (),
     r"takes `NFKB\{@cytoplasm, ~IKB\}`, which row 'd' makes"),
])
def test_a_chain_answers_as_round_fifty_five_found_it_should(rows, scheme, apart, verdict):
    """Round fifty-five."""
    _answers(rows, scheme, apart, verdict)


@pytest.mark.parametrize("rows, scheme, apart, verdict", [
    # What turns, drains or makes only a form the scheme leaves out drives nothing, of a molecule
    # made new too.
    *[(("a: S -> P{-pS1, -pT2} by E", "c: K phosphorylates P at S1", "d: J phosphorylates P at T2",
        f"e: {last}"), f"S() >> P(T2='u', S1='p') @ k*amount(enz_1)/(1+amount(enz_2))*amount({u})",
       (), r"no path leads from \['e'\]") for last, u in (
        ("U dephosphorylates P{pT2} at S1", "enz_3"), ("P{pT2} -> W by U", "subj_3"),
        ("X -> P{pT2, -pS1} by U", "subj_3"))],
    (("a: S -> P{-pS1} by E", "c: K phosphorylates P at S1", "d: N binds P",
      "e: U dephosphorylates P{!N} at S1"),
     "S() >> P(n=None, S1='p') @ k*amount(enz_1)/(1+amount(members_0_2))*amount(enz_3)", (),
     r"no path leads from \['e'\]"),
    # What a row acts by is given round where the rate reads it.
    (("a: E + S -> ES", "b: ES -> E + P", "d: S + M -> W0", "e: ES + N -> W1 + E"),
     "S() >> P() @ k/(1+amount(obj_from_1_2))", (), "row 'e' .*N, an input of it, is read nowhere"),
    # What the scheme leaves unwritten of a product is no claim, nor of what acts on it.
    (("a: S -> P by E", "r: P inhibits E", "b: K phosphorylates P at S1", "f: F inhibits P{pS1}"),
     "S() >> P() @ k/(1+amount(subj_1))*amount(subj_3)*amount(enz)", (),
     {"activated_by": ["K", "F"], "inhibited_by": ["P"]}),
    (("a: S -> P by E", "f: F inhibits P{pS1}"), "S() >> P() @ k*amount(subj_1)", (),
     r"no path leads from \['f'\]"),
    *[(("a: S -> P by E", f"r: {row}", "f: F inhibits P"), "S() >> P(activity='active') @ "
       f"k/(1+amount({read}))/(1+amount(subj_2))", (), {"inhibited_by": ["P", "F"]})
      for row, read in (("P inhibits E", "subj_1"), ("P{activity:on} inhibits E", "subj_1"))],
    # Reading what a row acts by is advised where it helps.
    (("c: I is produced", "b: I -> P by U", "a: I is degraded"), "None >> P() @ k*amount(subj)",
     (), "row 'a' .*it acts by nothing a rate reads: bind it apart"),
    # A loss of one form drives nothing beside that of another, in one row or two.
    *[(("a: S -> P by E", "c: F phosphorylates P at S1", *lost),
       "S() >> P(S1='u') @ k*amount(subj)/(1+amount(enz))", (), f"no path leads from {left}")
      for lost, left in ((("d: P is degraded",), r"\['d'\]"),
                         (("d: P{-pS1} is degraded", "e: P{pS1} is degraded"), r"\['d', 'e'\]"))],
    # The nearest is what the rows it may take come to.
    (("a: TF increases MDM2", "b: MDM2 binds TP53", "d: BTRC decreases MDM2"),
     "TP53(mdm2=None) >> None @ k*amount(subj_0)*amount(subj_2)", (),
     r"the nearest they come is `TP53 -> MDM2\{!TP53\}`"),
    # What a by-product goes into hides neither where a step's own substrate comes from, nor that
    # another row makes the product, nor that a step is taken back.
    *[(("a: Z -> S + Q by J", "b: S -> P by K", *more), "S() >> P() @ k*amount(subj_1)", (),
       "takes `S`, which row 'a' makes") for more in ((), ("c: Q + S -> W by F",))],
    *[(("a: S -> P by K", "b: X -> P + Q by J", *more), "S() >> P() @ k*amount(subj_0)", (),
       f"by row 'b', {_ANOTHER}") for more in (
        (), ("c: Q + P -> W by F",), ("c: Q + S -> W by F",))],
    *[(("a: S -> P by K", "b: P + X -> S + Q by F", *more), "S() >> P() @ k*amount(subj_0)", (),
       "is taken back by row 'b'") for more in ((), ("c: Q + S -> W by G",))],
    # One product made of another is another way to it, however far on; so is one made of
    # something else beside a source of it.
    *[(("a: FBP -> DHAP + G3P by ALDOA", "b: DHAP -> G3P by TPI1", *more), f"FBP() >> DHAP() + "
       f"{made}() @ k*amount(subj_0)", (), f"by row 'b', {_ANOTHER}") for more, made in (
        ((), "G3P"), (("c: G3P -> BPG by GAPDH",), "BPG"))],
    *[(("a: IMPDH2 increases GMP", "b: GUA -> GMP by HPRT1", f"c: GMP{more} by GUK1"),
       f"{scheme} @ k*amount(subj_0)*amount(subj_1)", (), f"by row 'b', {_ANOTHER}")
      for more, scheme in ((" -> GDP", "None >> GDP()"),
                           (" + ATP -> GDP + ADP", "ATP() >> GDP() + ADP()"))],
    # More than one turn is several, whole or not.
    *[(("a: A + A -> D by E", "d: D -> B + B by F"), f"{'+'.join(['A()'] * n)} >> "
       f"{'+'.join(['B()'] * n)} @ k", (), "is several turns of its rows: write `2 A -> 2 B`")
      for n in (3, 4)],
    # A row beside the steps works by how much of the product it changes, a dimer holding two.
    (("s: S -> P by E", "d: P + P -> P{!P} by N"), "S() >> P() @ k/(1+amount(subj_1))", (),
     r"no path leads from \['d'\]"),
    (("s: S -> P by E", "d: P + P -> D by N"), "S() >> P() @ k/(1+amount(subj_1))", (),
     {"inhibited_by": ["N"]}),
    # Undoing what sends the substrate to a drain works against that, in either spelling.
    *[(("a: CTNNB1 -> CTNX by CREBBP", "b: GSK3B phosphorylates CTNNB1 at S33",
        "c: BTRC decreases CTNNB1{pS33}", "d: PPP2CA dephosphorylates CTNNB1 at S33"),
       f"CTNNB1({site}) >> CTNX() @ k*amount(subj_0)*(1+amount(enz_3))/(1+amount(enz_1))"
       "/(1+amount(subj_2))", (),
       {"activated_by": ["CREBBP", "PPP2CA"], "inhibited_by": ["GSK3B", "BTRC"]})
      for site in ("S33='u'", "")],
    (("a: CTNNB1 -> CTNX by CREBBP", "b: AXIN1 binds CTNNB1", "c: BTRC decreases CTNNB1{!AXIN1}",
      "d: TNKS decreases AXIN1", "e: XAV939 inhibits TNKS"), "CTNNB1(axin1=None) >> CTNX() @ "
     "k*(1+amount(subj_3))/(1+amount(subj_4))/(1+amount(subj_2))", (),
     {"activated_by": ["TNKS"], "inhibited_by": ["BTRC", "XAV939"]}),
    # A path ends at what the reaction makes, whatever that holds back.
    (("a: GLC -> G6P by HK1", "f: G6P inhibits HK1", "p: G6P -> F6P by GPI", "i: E4P inhibits GPI"),
     "GLC() >> G6P() @ k*amount(subj_0)/(1+amount(subj_1))/(1+amount(subj_2))*(1+amount(subj_3))",
     (), {"activated_by": ["HK1", "E4P"], "inhibited_by": ["G6P", "GPI"]}),
    (("a: K phosphorylates S at S1", "f: S{pS1} inhibits K", "p: PPP2CA dephosphorylates S at S1",
      "i: OKA inhibits PPP2CA"), "S(S1='u') >> S(S1='p') @ k*amount(enz_0)*(1+amount(subj_3))"
     "/(1+amount(subj_1))/(1+amount(enz_2))", (),
     {"activated_by": ["K", "OKA"], "inhibited_by": ["S", "PPP2CA"]}),
    # A loss into a form only another molecule's row takes is a loss, in one row or two.
    *[(("a: HK1 phosphorylates EGFR at Y5", *moves), "EGFR(Y5='u', loc='cytoplasm') >> "
       "EGFR(Y5='p', loc='cytoplasm') @ k*amount(enz)", (), f"no path leads from {left}")
      for moves, left in ((("b: EGFR moves from cytoplasm to nucleus",), r"\['b'\]"),
                          (("b: EGFR{pY5} moves from cytoplasm to nucleus",
                            "c: EGFR{-pY5} moves from cytoplasm to nucleus"), r"\['b', 'c'\]"))],
    # A partner is read bound to what its row writes it bound to, whatever kind of row.
    *[(("a: CYCS binds APAF1", "b: APAF1 binds CASP9", f"c: {row}"), f"{scheme} @ "
       "k*amount(members_0_0)*amount(members_1_1)", (), {"activated_by": ["CYCS", "CASP9"]})
      for row, scheme in (
        ("CASP9{!APAF1{!CYCS}} phosphorylates CASP3 at S7", "CASP3(S7='u') >> CASP3(S7='p')"),
        ("CASP3{-pS7} -> CASP3{pS7} by CASP9{!APAF1{!CYCS}}", "CASP3(S7='u') >> CASP3(S7='p')"),
        ("CASP9{!APAF1{!CYCS}} decreases CASP3", "CASP3() >> None"))],
    *[(("a: CYCS binds APAF1", "b: APAF1 binds CASP9", f"c: {row}", "d: CASP9 -> CASP9X by CASP8"),
       "CASP9() >> CASP9X() @ k*amount(subj_3)/(1+amount(members_0_0)*amount(members_0_1)"
       "*amount(subj_2))", (), {"activated_by": ["CASP8"], "inhibited_by": ["CYCS", "APAF1",
                                                                          "XIAP"]}) for row in (
        "XIAP decreases CASP9{!APAF1{!CYCS}}", "CASP9{!APAF1{!CYCS}} -> WASTE by XIAP")],
    # Made inactive, a molecule is asked after as any other; left so, of what was there, it is not.
    *[(("a: MMP14P -> MMP14{activity:off} + PROPEP by FURIN", f"d: {row}"),
       "MMP14P() >> MMP14(activity='inactive') + PROPEP() @ k*amount(subj_0)/(1+amount(subj_1))",
       (), {"activated_by": ["FURIN"], "inhibited_by": [by]}) for row, by in (
        ("CTSB decreases MMP14{activity:off}", "CTSB"), ("PLG activates MMP14", "PLG"))],
])
def test_a_chain_answers_as_round_fifty_six_found_it_should(rows, scheme, apart, verdict):
    """Round fifty-six."""
    _answers(rows, scheme, apart, verdict)


_CIS = ("a: VAMP2 + STX1A + VES -> CIS + FUSED", "b: CIS + ATP -> VAMP2 + STX1A + ADP by NSF")
_LDH_ALD = ("l: PYR + NADH -> LAC + NAD by LDH", "m: ALA + NAD -> PYR + NADH + NH4 by ALD")
_NRF2 = ("r0: KEAP1 binds NFE2L2", "r1: KEAP1 -> KOX by ROS",
         "r2: NFE2L2{~KEAP1} moves from cytoplasm to nucleus")
_NRF2_LAW = ("NFE2L2(loc='cytoplasm') >> NFE2L2(loc='nucleus') @ k*(1+amount(subj_1))"
             "/(1+amount(subj_3))/(1+amount(members_0_0))*amount(obj_from_0_3)")
_NS5B = ("a: DNA -> RNA by POLR2A", "b: NS5B + RNA -> RC", "c: RC -> NS5B + RNA + RNA")
_IKBA = ("a: NFKB + IKBA -> NI", "b: NI -> NFKB + IKBAP by IKBKB", "c: IKBAP -> IKBUB by BTRC",
         "d: IKBUB -> IKBAP by USP15")


@pytest.mark.parametrize("rows, scheme, apart, verdict", [
    # What goes round, and what is made on the way, is read or not.
    *[(_CIS, "VES() + ATP() >> FUSED() + ADP() @ k*amount(subj)" + "".join(
        f"*amount({r})" for r in read), (), {"activated_by": [*names, "NSF"]})
      for read, names in (((), ()), (("obj_from_0_0",), ("VAMP2",)), (
          ("obj_from_0_0", "obj_from_1_0"), ("VAMP2", "STX1A")))],
    (_CIS, "VES() + ATP() >> FUSED() + ADP() @ k*amount(obj_from_0_1)", (),
     {"activated_by": ["CIS"]}),
    *[(_LDH_ALD, f"ALA() >> LAC() + NH4() @ k*amount(subj_0)*amount(subj_1){read}", (),
       {"activated_by": names}) for read, names in (("", ["LDH", "ALD"]), (
           "*amount(obj_from_0_0)*amount(obj_from_1_0)", ["LDH", "PYR", "NADH", "ALD"]))],
    # A row taking only what others make is shown by a read of it.
    (("c: S -> I", "b: I -> P by U", "a: I is degraded"),
     "S() >> P() @ k*amount(subj)*amount(obj_from_1)", (), {"activated_by": ["I", "U"]}),
    (("c: I is produced", "b: I -> P by U", "a: I is degraded"),
     "None >> P() @ k*amount(subj)*amount(obj_from)", (),
     r"its rate reads I, which \['c'\] make of nothing"),
    *[(("a: K -> B", "b: B -> E + K{pS1}", "c: E phosphorylates A at S1"),
       f"A(S1='u') >> A(S1='p') @ k*amount({x})", (), {"activated_by": [name]})
      for x, name in (("obj_from_0", "K"), ("obj_to_0", "B"))],
    # An enzyme given back is told by its whole round, spelt in one row or two.
    (_NS5B, "DNA() >> RNA() @ k*amount(subj)*(1+amount(obj_from_0_1))", (),
     {"activated_by": ["POLR2A", "NS5B"]}),
    (("a: DNA -> RNA by POLR2A", "b: RNA -> RNA + RNA by NS5B"),
     "DNA() >> RNA() @ k*amount(subj_0)*(1+amount(subj_1))", (),
     {"activated_by": ["POLR2A", "NS5B"]}),
    # Not a complex whose NFE2L2 its round uses up, and another row sets free.
    ((*_NRF2, "r3: KEAP1{!NFE2L2} -> KEAP1{~NFE2L2} + G2 by DIS"), _NRF2_LAW,
     ("n: KEAP1 binds NFE2L2",), {"inhibited_by": ["KEAP1", "DIS"],
                                         "activated_by": ["ROS"], "modulated_by": ["KEAP1"]}),
    # A molecule made new is as its row makes it, by one of itself too.
    *[(("x: D inhibits A", "z: C -> A by A"), f"C() >> A({state}) @ k/(1+amount(subj_0))", (),
       {"inhibited_by": ["D"]}) for state in ("", "activity='active'")],
    (("x: D inhibits A", "z: C -> A by A"), "C() >> A(activity='inactive') @ k*amount(subj_0)", (),
     {"activated_by": ["D"]}),
    # So is a row making what the reaction takes out of what it makes.
    *[(rows, f"S() >> P() @ k{rate}", (), f"takes `S`, which row '{by}' makes: .* or bind it apart")
      for rows, rate, by in (
        (("a: S -> P by E", "b: P -> P + S by F"), "*amount(subj_0)/(1+amount(subj_1))", "b"),
        (("a: S -> P by E", "b: F + P -> FP", "c: FP -> F + P + S"),
         "*amount(subj)/(1+amount(obj_from_0_1))", "c"))],
    # A row leading only to a by-product is told by that.
    (_IKBA, "NI() >> NFKB() + IKBAP() @ k*amount(subj_1)*(1+amount(subj_3))/(1+amount(subj_2))"
     "/(1+amount(obj_from_1_0))", (),
     {"activated_by": ["IKBKB", "USP15"], "inhibited_by": ["IKBA", "BTRC"]}),
    # A control row its reaction needs is a step, its subject read or not.
    *[(("a: RAC1{gtpbound:off} + ARHGDIA -> RACGDI", f"g: {row}"),
       f"RAC1(gtpbound='active') + ARHGDIA() >> RACGDI() @ k{read}", ("v: VAV1 is a GEF for RAC1",),
       kinds)
      for row, role in (("ARHGAP1 is a GAP for RAC1", "gap"), (
          "RAC1{gtpbound:on} -> RAC1{gtpbound:off} by ARHGAP1", "subj"))
      for read, kinds in (("", {}), (f"*amount({role})", {"activated_by": ["ARHGAP1"]}))],
])
def test_a_chain_answers_as_round_fifty_six_settled_it(rows, scheme, apart, verdict):
    """Round fifty-six, after."""
    _answers(rows, scheme, apart, verdict)


_VEV = ("a: S -> P by EV", "c: E + V -> EV")
_VEB = ("a: S -> P by E{!V}", "c: V binds E")
_GOL = ("a: FBP -> DHAP + G3P by ALDOA", "b: DHAP -> GOLP by GPD1", "c: GOLP -> DHAP by GPD2")


@pytest.mark.parametrize("rows, scheme, apart, verdict", [
    # Rows making what the reaction takes out of another molecule do whatever they hand back.
    *[(("a: S -> P by E", *rows), f"S() >> P() @ k{rate}", (),
       r"takes `S`, which row '\w' makes: write that row a step of it, "
       r"`X(\{~P\})? -> P(\{~X\})?`, or bind it apart$") for rows, rate in (
        (("f: P + X -> S + P by J",), "/(1+amount(subj_1))"),
        (("f: P + X -> M by J", "h: M -> S + P by H"), "/(1+amount(subj_1))*amount(subj_2)"),
        (("f: P + X -> M", "g: M -> N", "h: N -> S + P"), "/(1+amount(obj_from_1_1))"),
        (("f: X binds P", "h: X{!P} -> S + P"), "*(1+amount(members_0_1))"),
        (("f: F + P -> FP", "h: FP + X -> F + P + S"), "/(1+amount(obj_from_0_1))"))],
    (("a: S -> P by E", "b: J + P -> JP", "c: JP -> J + S"),
     "S() >> P() @ k*amount(subj)/(1+amount(obj_from_0_1))", (),
     {"activated_by": ["E"], "inhibited_by": ["J"]}),
    # What it is with such a row a step is named, one multiplying what it takes too.
    (("a: S -> I", "b: I -> P", "f: I -> S + S by J"), "S() >> P() @ k", (),
     r"takes `S`, which row 'f' makes: write that row a step of it, `nothing -> P`"),
    (("a: S -> I", "b: I -> P", "f: I -> S + S by J"), "None >> P() @ k*amount(subj_2)", (),
     {"activated_by": ["J"]}),
    # A row only giving a molecule back, whatever it spends, makes none of it anew.
    *[((*rows, last), f"S() >> P() @ k*amount({v})/(1+amount(obj_from_0_2))", (),
       {"activated_by": ["V"], "inhibited_by": ["N"]}) for rows, last, v in (
        (_VEV, "e: N + EV -> V", "obj_from_1_1"), (_VEV, "e: N + EV -> W + V", "obj_from_1_1"),
        (_VEB, "e: N + E{!V} -> V", "members_0_1"))],
    # And its own input is read, whatever goes round.
    *[((*_VEV, last), "S() >> P() @ k*amount(obj_from_1_1)", (),
       r"row 'e' .*: N, an input of it, is read nowhere") for last in (
        "e: N + EV -> W + V", "e: EV -> W + V by N")],
    # A path stands for no drain it reaches by another of the same.
    *[((*rows, *last), f"S() >> P() @ k*amount({v})/(1+amount({n}))", (),
       r"row 'd' .*: M, an input of it, is read nowhere") for rows, last, v, n in (
        (_VEV, ("d: EV -> W0 + E by M", "e: EV -> W1 by N"), "obj_from_1_1", "subj_3"),
        (_VEB, ("d: M decreases E", "e: N + E{!V} -> nothing"), "members_0_1", "obj_from_0_3"))],
    # Nor one through the product for what copies that.
    *[(("a: S -> P by E", b, "g: P -> P + P by G"),
       "S() >> P() @ k*amount(subj_0)/(1+amount(subj_1))", (), verdict) for b, verdict in (
        ("b: P -> S by F", "takes `S`, which row 'b' makes"),
        ("b: P -> W by F", "row 'g' .*: G, an input of it, is read nowhere"))],
    # A row making the product, beside one taking it back, makes what the reaction takes.
    *[((f"a: {s} -> {p} by E", f"b: {p} -> {s} by F", f"j: J increases {p}"),
       f"{s}() >> {p}() @ k*amount(subj_0)/(1+amount(subj_1))*(1+amount(subj_2))", (),
       f"takes `{s}`, which row 'b' makes: write that row a step of it, or bind it apart")
      for s, p in (("S", "P"), ("CORTISONE", "CORTISOL"))],
    # Activation, as its conversion: another way, or making what the reaction writes it takes.
    *[(("a: A{activity:off} + ATP -> A{activity:on} + ADP by K", x),
       "A(activity='inactive') + ATP() >> A(activity='active') + ADP() @ "
       "k*amount(subj_0)*(1+amount(subj_1))", (), "by row 'x', its rows do another way") for x in (
        "x: X activates A", "x: A{activity:off} -> A{activity:on} by X")],
    *[((x, "b: A{activity:on} -> B"), scheme, (), verdict) for x, role in (
        ("x: X activates A", "obj"), ("x: A{activity:off} -> A{activity:on} by X", "obj_from_0"))
      for scheme, verdict in (
          ("A(activity='active') >> B() @ k*amount(subj)",
           r"takes `A\{activity:on\}`, which row 'x' makes: .* `A\{activity:off\} -> B`"),
          (f"{role}() >> B() @ k*amount(subj)", {"activated_by": ["X"]}))],
    # A row making one of several products alone, by a round of its own or not, drives nothing,
    # whatever drains that.
    *[(("a: DNA + NTP -> RNA + PPI by POLR2A", *rows),
       f"DNA() + NTP() >> RNA() + PPI() @ k*(1+amount({n})){rate}", (), "no path leads from "
       + re.escape(str([x[0] for x in rows if x != "d: RC -> NS5B + RNA" and x[0] != "f"])))
      for rows, n, rate in (
        (("b: RNA -> RNA + RNA by NS5B",), "subj_1", ""),
        (("b: NS5B + RNA -> RC", "c: RC -> NS5B + RNA + RNA"), "obj_from_0_1", ""),
        (("b: NS5B + RNA -> RC", "c: RC -> NS5B + RNA + RNA", "d: RC -> NS5B + RNA"),
         "obj_from_0_1", ""),
        (("b: J increases RNA",), "subj_1", ""),
        (("b: J increases RNA", "f: F decreases RNA"), "subj_1", "/(1+amount(subj_2))"),
        (("b: J increases RNA", "f: F decreases PPI"), "subj_1", "/(1+amount(subj_2))"),
        (("j: J activates H", "h: H increases RNA", "f: F decreases RNA"), "subj_1",
         "/(1+amount(subj_3))"))],
    # One making them all does, as does a drain of one, or what one alone turns against it.
    *[(("a: S -> P + Q by K", *rows), f"S() >> P() + Q() @ k*{rate}", (), verdict)
      for rows, rate, verdict in (
        (("b: P + Q -> P + Q + P + Q by J",), "(1+amount(subj_1))", {"activated_by": ["J"]}),
        (("f: F decreases P",), "1/(1+amount(subj_1))", {"inhibited_by": ["F"]}),
        (("f: P -> W by F", "g: W -> P by G"), "(1+amount(subj_2))/(1+amount(subj_1))",
         {"inhibited_by": ["F"], "activated_by": ["G"]}),
        (("b: J increases P", "i: P inhibits K"), "1/(1+amount(subj_1))",
         {"inhibited_by": ["J"]}))],
    # A way back on one product, whatever uses up the other.
    *[((*_GOL, *rows), f"FBP() >> GOLP() + G3P() @ k/(1+amount(subj_2)){rate}", (), verdict)
      for rows, rate, verdict in (
        ((), "", {"inhibited_by": ["GPD2"]}),
        (("d: G3P -> BPG by GAPDH",), "/(1+amount(subj_3))", {"inhibited_by": ["GPD2", "GAPDH"]}),
        (("d: GAPDH decreases G3P",), "/(1+amount(subj_3))", {"inhibited_by": ["GPD2", "GAPDH"]}),
        # GPD1 makes GOLP alone, but only ALDOA G3P, with DHAP.
        *[((f"d: J increases {x}",), "*(1+amount(subj_3))",
           {"inhibited_by": ["GPD2"], "activated_by": ["J"]}) for x in ("DHAP", "GOLP")],
        (("d: J increases G3P",), "*(1+amount(subj_3))", r"no path leads from \['d'\]"))],
    # A round of an enzyme's, what it only lets go of again beside it.
    *[(("a: GLC + ATP -> G6P + ADP by HK1", "b: PKM + ADP + PEP -> PKC",
        "c: PKC -> PKM + ATP + PYR", *rows),
       "GLC() + ATP() >> G6P() + ADP() @ k*amount(subj)/(1+amount(obj_from_0_1))", (),
       "is taken back by row 'b' and 'c'") for rows in ((), ("d: PKC -> PKM + ADP + PEP",))],
    *[(("a: DNA -> RNA by POLR2A", "b: NS5B + RNA + NTP -> RC",
        "c: RC -> NS5B + RNA + RNA + PPI", *rows),
       "DNA() >> RNA() @ k*amount(subj)*(1+amount(obj_from_0_1))", (),
       "its rows do another way, `NTP -> RNA \\+ PPI`") for rows in (
        (), ("d: RC -> NS5B + RNA + NTP",))],
    *[(("a: GLC -> G6P by HK1", "b: GCK + GLC + PPI -> GCX", "c: GCX -> GCK + G6P + PI", *rows),
       "GLC() >> G6P() @ k*amount(subj)*(1+amount(obj_from_0_1))", (),
       {"activated_by": ["HK1", "GCK"]}) for rows in ((), ("d: GCX -> GCK + GLC + PPI",))],
    # What a round of the steps makes of nothing is as new as what one of them makes so.
    (("a: SKP2 + CKS1 -> SC", "b: E2F1 + PROM -> EP", "c: EP -> E2F1 + PROM + CKS1"),
     "SKP2() >> SC() @ k*amount(obj_from_0_1)", (), {"activated_by": ["E2F1"]}),
    (("a: S + C -> P", "b: NN -> C + NH by F", "c: NH -> NN by R"),
     "S() >> P() @ k*amount(subj_1)*amount(subj_2)", (), {"activated_by": ["F", "R"]}),
    # A rate reading that makes them add nothing to it; what they make of what it takes may be read.
    *[(("a: SKP2 + CKS1 -> SC", *made), f"SKP2() >> SC() @ k*{rate}amount(obj_from_1_0)", (),
       "its rate reads CKS1, which " + re.escape(str([x[0] for x in made])) + " make of nothing")
      for made, rate in (
        (("b: E2F1 increases CKS1",), ""), (("b: E2F1 increases CKS1",), "amount(subj_1)*"),
        (("b: E2F1 + PROM -> EP", "c: EP -> E2F1 + PROM + CKS1"), "amount(obj_from_0_1)*"))],
    (("t: TF increases S", "a: S -> I by K", "b: I -> P by E"),
     "None >> P() @ k*amount(obj_from_2)", (),
     r"its rate reads I, which \['a', 't'\] make of nothing"),
    (("a: S -> I by K", "b: I -> P by E"), "S() >> P() @ k*amount(obj_from_1)", (),
     {"activated_by": ["I"]}),
    # A row making what the reaction takes is no other way to it, for the ADP both make.
    (("a: GLC + ATP -> G6P + ADP by HK1", "b: G6P -> F6P by GPI", "c: F6P + ATP -> FBP + ADP by "
      "PFKL"), "F6P() + ATP() >> FBP() + ADP() @ k*amount(subj_0)*amount(subj_1)*amount(subj_2)",
     (), "takes `F6P`, which row 'b' makes"),
    # What the reaction is made through and a row beside gives back is no other source of it.
    (("a: A + NAD -> D + NADH by G", "b: A + ATP -> B + ADP by F", "c: D + ADP -> A + ATP by H",
      "d: C + ADP -> A + ATP by E"),
     "C() >> B() @ k*amount(subj_1)*amount(subj_3)*(1+amount(subj_2))/(1+amount(subj_0))", (),
     {"activated_by": ["F", "H", "E"], "inhibited_by": ["G"]}),
    # A by-product tells of an input only where nothing it does leads to more.
    (("a: NFKB + IKBA -> NI", "b: NI -> NFKB + IKBAP by IKBKB", "c: IKBAP -> IKBUB by BTRC",
      "d: IKBUB -> IKBAP by X", "e: X inhibits IKBKB"),
     "NI() >> NFKB() + IKBAP() @ k*amount(subj_1)/(1+amount(obj_from_1_0))/(1+amount(subj_2))"
     "/(1+amount(subj_3))", (),
     {"activated_by": ["IKBKB"], "inhibited_by": ["IKBA", "BTRC", "X"]}),
    # And what a loop starts with, that the reaction's own makes, is none of what is there.
    (("a: HSP90 binds NR3C1", "b: NR3C1{~HSP90} binds CORT", "c: HSP90 -> HX by HH",
      "d: MDM2 decreases NR3C1"), "NR3C1(cort=None) + CORT(nr3c1=None) >> "
     "CORT(nr3c1=1) % NR3C1(cort=1) @ k*(1+amount(subj_2))/(1+amount(subj_3))", (),
     {"activated_by": ["HH"], "inhibited_by": ["MDM2"]}),
    # Of two products, one the rows make of what the first step takes without the other tells less.
    (("a: S + NAD -> I + NADH by K", "b: I -> P by J", "c: Q + NADH -> R + NAD by N",
      "d: NADH -> NAD by TT"),
     "S() + Q() >> P() + R() @ k*amount(subj_0)*amount(subj_2)/(1+amount(subj_3))", (),
     {"inhibited_by": ["TT"]}),
    # The substrate, bound as it acts, is the substrate.
    (("d: STAT3{!RAF1} inhibits AKT1", "e: STAT3 -> SY by AKT1"),
     "obj_from() >> obj_to() @ k*amount(subj_1)/(1+amount(subj_0))", ("z: STAT3 binds RAF1",),
     {"activated_by": ["AKT1"], "inhibited_by": ["STAT3"]}),
    (("a: S -> P by E", "b: F + X -> C1", "c: C1 -> F + P", "d: F + P -> C2", "e: C2 -> F + X"),
     "S() >> P() @ k*amount(subj)*(1+amount(obj_from_0_1))", (),
     {"activated_by": ["E"], "modulated_by": ["F"]}),
    *[(("a: S -> M by E1", "b: M + A -> P + B by E2", *rows),
       f"S() + A() >> P() + B() @ k*(1+amount({f}))", (), {"activated_by": ["F"]}) for rows, f in (
        (("c: B -> B + M by F",), "subj_2"),
        (("c: F + B -> C", "d: C -> F + B + M"), "obj_from_0_2"))],
])
def test_a_chain_answers_as_round_fifty_seven_found_it_should(rows, scheme, apart, verdict):
    """Round fifty-seven."""
    _answers(rows, scheme, apart, verdict)


_PFK = "a: F6P + ATP -> FBP + ADP by PFKL"
_PFK_LAW = "F6P() + ATP() >> FBP() + ADP() @ k*amount(subj_0)"
_ALDO = ("a: FBP -> DHAP + G3P by ALDOA", "b: DHAP + G3P -> FBP by ALDOB")
_ALDO_LAW = "FBP() >> DHAP() + G3P() @ k*amount(subj_0)/(1+amount(subj_1))"
_TRI = ("a: FBP -> DHAP + G3P by ALDOA", "b: DHAP -> GOLP by GPD1", "c: G3P -> BPG by GAPDH")
_HK = ("h: HK1 + GLC + ATP -> HGA", "i: HGA -> HK1 + G6P + ADP")
_ACS = ("a: PYR -> ACETATE by POXB", "b: ACETATE -> ACCOA by ACSS2")
_ACS_LAW = "PYR() >> ACCOA() @ k*amount(subj_0)*amount(subj_1)"
_ACKA = "c: ACETATE + ATP -> ACP + ADP by ACKA"
_PKM, _GPT = "a: PEP + ADP -> PYR + ATP by PKM", "b: PYR -> ALA by GPT"
_CLP = ("a: PRE -> PLUS + MINUS by CLP", "b: PLUS + MINUS -> DS by HYB")


@pytest.mark.parametrize("rows, scheme, apart, verdict", [
    # A complex taken apart again changes nothing its round says: HK1 spends PFKL's ATP.
    *[((_PFK, *rows), f"{_PFK_LAW}/(1+amount({read}))", (),
       {"activated_by": ["PFKL"], "inhibited_by": ["HK1"]}) for rows, read in (
        (("h: GLC + ATP -> G6P + ADP by HK1",), "subj_1"), (_HK, "obj_from_0_1"),
        ((*_HK, "j: HGA -> HK1 + GLC + ATP"), "obj_from_0_1"),
        (("h: HK1 + GLC -> HG", "i: HG + ATP -> HGA", "l: HGA -> HK1 + G6P + ADP",
          "m: HG -> HK1 + GLC", "n: HGA -> HG + ATP"), "obj_from_0_1"))],
    *[((_PFK, *_HK, *rows, "t: MYC increases FBP"),
       f"{_PFK_LAW}/(1+amount(obj_from_0_1))*(1+amount(subj_{3 + len(rows)}))", (),
       {"activated_by": ["PFKL", "MYC"], "inhibited_by": ["HK1"]})
      for rows in ((), ("j: HGA -> HK1 + GLC + ATP",))],
    *[((_PFK, *rows), f"{_PFK_LAW}*(1+amount({read}))", (), "takes `F6P`, which row") for rows, read
      in ((("h: FRUCTOSE + ATP -> F6P + ADP by HK1",), "subj_1"), *(
          (("h: HK1 + FRUCTOSE + ATP -> HFA", "i: HFA -> HK1 + F6P + ADP", *more), "obj_from_0_1")
          for more in ((), ("j: HFA -> HK1 + FRUCTOSE + ATP",))))],
    # A source of one of two products is one as a round too.
    *[((*_ALDO, *rows), f"{_ALDO_LAW}/(1+amount({read}))", (),
       {"activated_by": ["ALDOA"], "inhibited_by": ["ALDOB", "T"]}) for rows, read in (
        (("c: T increases G3P",), "subj_2"),
        (("c: T + D -> TD", "d: TD -> T + D + G3P"), "obj_from_0_2"),
        (("c: T + D -> TD", "d: TD -> T + D + G3P", "e: TD -> T + D"), "obj_from_0_2"))],
    # But of all that one step makes, or of what that takes, it drives, whatever drains it.
    *[((*_TRI, *rows), f"FBP() >> GOLP() + BPG() @ k*amount(subj_0){rate}", (), verdict)
      for rows, rate, verdict in (
        *[((*drain, f"j: IL6 increases {x}"), "/(1+amount(subj_3))" * len(drain)
           + f"*(1+amount(subj_{3 + len(drain)}))",
           {"activated_by": ["ALDOA", "IL6"], "inhibited_by": ["PGP"] * len(drain)})
          for x in ("BPG", "GOLP", "G3P") for drain in ((), ("f: G3P -> GLYC by PGP",))],
        (("j: IL6 increases FBPX", "l: FBPX activates ALDOA"), "*(1+amount(subj_3))",
         {"activated_by": ["ALDOA", "IL6"]}),
        *[(("w: GOLP + BPG -> LIPID by X", f"j: IL6 increases {x}"),
           "/(1+amount(subj_3))*(1+amount(subj_4))",
           {"activated_by": ["ALDOA", "IL6"], "inhibited_by": ["X"]}) for x in ("BPG", "G3P")],
        (("f: G3P -> GLYC by PGP", "g: GOLP -> DHAP by GPD2"),
         "/(1+amount(subj_3))/(1+amount(subj_4))",
         {"activated_by": ["ALDOA"], "inhibited_by": ["PGP", "GPD2"]}))],
    *[(("a: PRE -> PLUS + MINUS by CLP", "b: MINUS -> MINUS + PLUS by POLA", *rows),
       f"PRE() >> PLUS() + MINUS() @ k*amount(subj_0)*(1+amount(subj_1))*(1+amount({read}))", (),
       "no path leads from") for rows, read in (
        (("c: MINUS -> MINUS + MINUS by POLB",), "subj_2"),
        (("c: POLB + MINUS -> BM", "d: BM -> POLB + MINUS + MINUS"), "obj_from_0_2"))],
    # Beside a sink of both, either copies what the sink needs.
    *[((*_CLP, *rows), "PRE() >> PLUS() + MINUS() @ k*amount(subj_0)/(1+amount(subj_1))"
       f"/(1+amount({read}))", (), {"activated_by": ["CLP"], "inhibited_by": ["HYB", "POLA"]})
      for rows, read in ((("c: PLUS -> PLUS + MINUS by POLA",), "subj_2"), (
          ("c: POLA + PLUS -> AP", "d: AP -> POLA + PLUS + MINUS"), "obj_from_0_2"))],
    # What uses up a by-product is against it.
    *[((*_IKBA[1:], *rows, _IKBA[0]), "NI() >> NFKB() + IKBUB() @ k/(1+amount(subj_2))"
       f"/(1+amount(obj_from_1_{3 + len(rows)})){rate}", (),
       {"inhibited_by": ["USP15", *names, "IKBA"]}) for rows, rate, names in (
        ((), "", ()), (("e: PSMD4 decreases IKBUB",), "/(1+amount(subj_3))", ("PSMD4",)))],
    (("a: PIP2 -> DAG + IP3 by PLCG1", "b: DAG -> PA by DGKA", "c: IP3 -> IP2 by INPP5A",
      "d: PA -> DAG by PLPP1", "e: IP3 -> IP4 by ITPKA"),
     "PIP2() >> PA() + IP2() @ k/(1+amount(subj_3))/(1+amount(subj_4))", (),
     {"inhibited_by": ["PLPP1", "ITPKA"]}),
    (("a: NI -> NFKB + IKBAP by IKBKB", "b: NFKB + IKBA -> NI", "c: IKBAP -> IKBUB by BTRC",
      "d: NFKB + IKBAP -> NX by CUL3"), "NI() >> NFKB() + IKBAP() @ k/(1+amount(obj_from_1_1))"
     "/(1+amount(subj_2))/(1+amount(subj_3))", (), {"inhibited_by": ["IKBA", "BTRC", "CUL3"]}),
    # MARKK marks FOXO3 as fast, bound to GG or not.
    (("a: AKT1 phosphorylates FOXO3 at T32", "b: SGK1 phosphorylates FOXO3{pT32} at S253",
      "s: CDK2 phosphorylates FOXO3{pT32, pS253} at S315",
      "c: PPP1CA dephosphorylates FOXO3{pS253} at T32", "d: FOXO3{-pT32} binds GG",
      "e: MARKK phosphorylates FOXO3 at S9"),
     "FOXO3(S253='u', S315='u', S9='u', T32='u') >> FOXO3(S253='p', S315='p', S9='u', T32='p')"
     " @ k*amount(enz_0)/(1+amount(enz_3))/(1+amount(enz_5))/(1+amount(members_1_4))", (),
     r"no path leads from \['d'\]"),
    # RT stands for the row it acts in bound, which makes no RNA itself.
    (("a: DNA -> RNA by POLR2A", "c: CDNA -> RNA by RNAP", "b: RT binds RNA",
      "d: RT{!RNA} -> RT{!RNA} + CDNA"),
     "DNA() >> RNA() @ k*amount(subj_0)*(1+amount(subj_1))*(1+amount(members_0_2))", (),
     {"activated_by": ["POLR2A", "RNAP", "RT"]}),
    # An enzyme's whole round tells, on the way too, not the half that binds.
    *[(("a: DNA -> RNA by POLR2A", "c: CDNA -> RNA by RNAP", *rows),
       f"DNA() >> RNA() @ k*(1+amount(subj_1))*(1+amount({read}))", (),
       {"activated_by": ["RNAP", "RT"]}) for rows, read in (
        (("b: RNA -> RNA + CDNA by RT",), "subj_2"),
        (("b: RT + RNA -> RTR", "d: RTR -> RT + RNA + CDNA"), "obj_from_0_2"))],
    (("a: GLYCEROL3P -> DHAP by GPD1", "b: BPG -> G3P by GAPDH", "c: DHAP + G3P -> FBP by ALDOA",
      "d: TPI1 + DHAP -> TD", "e: TD -> TPI1 + G3P"),
     "GLYCEROL3P() + BPG() >> FBP() @ k*(1+amount(obj_from_0_3))", (), {"modulated_by": ["TPI1"]}),
    *[(("a: FBP -> DHAP + G3P by ALDOA", "b: J + DHAP -> JP", "c: JP -> J + DHAP + DHAP", *rows,
        "d: DHAP inhibits ALDOA"), "FBP() >> DHAP() + G3P() @ k/(1+amount(obj_from_0_1))"
       f"/(1+amount(subj_{3 + len(rows)}))", (), {"inhibited_by": ["DHAP", "J"]})
      for rows in ((), ("e: JP -> J + DHAP",))],
    # Nor is it a round where its other rows do as much without it, bound or free alike.
    *[(("p: PARP1 -> CPARP by CASP3{~XIAP}", "x: XIAP binds CASP3", f"b: {held} binds DEC", row),
       f"PARP1() >> CPARP() @ k*amount(subj_0)/(1+amount(members_0_1)){rate}"
       "*(1+amount(members_1_2))", (), r"no path leads from \['b'\]")
      for held in ("XIAP", "XIAP{~CASP3}") for row, rate in (
        ("m: XIAP -> XC by HTRA2", "*(1+amount(subj_3))"),
        ("m: HTRA2 decreases XIAP", "*(1+amount(subj_3))"), ("m: XIAP is degraded", ""))],
    (("p: BAX{~BCL2} + BAX{~BCL2} -> BAX2", "x: BCL2 binds BAX", "d: BCL2 binds BAD",
      "r: BAD{!BCL2} -> BAD + BCL2 by AKT1", "h: BAX -> GX by HH"),
     "BAX() + BAX() >> BAX2() @ k/(1+amount(members_0_1))/(1+amount(members_1_2))"
     "/(1+amount(subj_3))/(1+amount(subj_4))", (), "no path leads from"),
    # A row is told with those taking on what it makes, itself and on the way, as one row is.
    *[((*_ACS, *rows), f"{_ACS_LAW}{rate}", (), {"activated_by": ["POXB", "ACSS2", *names[0]],
                                                "inhibited_by": names[1], "modulated_by": names[2]})
      for rows, rate, names in (
        (("c: ACETATE + ATP -> ACCOA + ADP by ACKA",), "*(1+amount(subj_2))", (["ACKA"], [], [])),
        ((_ACKA, "d: ACP -> ACCOA by PTA"), "*(1+amount(subj_2))*(1+amount(subj_3))",
         (["ACKA", "PTA"], [], [])),
        ((_ACKA, "d: ACP -> ACCOA by PTA", "e: SRC activates ACKA"),
         "*(1+amount(subj_2))*(1+amount(subj_3))*(1+amount(subj_4))",
         (["ACKA", "PTA", "SRC"], [], [])),
        ((_ACKA, "d: ACP -> ACY by H", "e: ACY -> ACCOA by PTA"),
         "*(1+amount(subj_2))*(1+amount(subj_3))*(1+amount(subj_4))",
         (["ACKA", "H", "PTA"], [], [])),
        # In one row or two.
        (("c: ACKA + ACETATE -> AA", "e: AA + ATP -> ACKA + ACP + ADP", "d: ACP -> ACCOA by PTA"),
         "*(1+amount(obj_from_0_2))*(1+amount(subj_4))", (["ACKA", "PTA"], [], [])),
        (("c: ACETATE + N -> ACP", "d: ACP -> ACCOA by PTA"),
         "*(1+amount(obj_from_1_2))*(1+amount(subj_3))", (["N", "PTA"], [], [])),
        ((_ACKA, "d: ACP -> ACCOA by PTA", "e: ACP -> W by H"),
         "*(1+amount(subj_2))*(1+amount(subj_3))/(1+amount(subj_4))", (["PTA"], ["H"], ["ACKA"])))],
    # Giving back what rows beside made it of is no gain by what a molecule does elsewhere.
    *[((_PKM, *rows),
       f"PEP() + ADP() >> PYR() + ATP() @ k*amount(subj_0)/(1+amount(subj_1)){rate}", (),
       {"activated_by": ["PKM", *names[0]], "inhibited_by": names[1]}) for rows, rate, names in (
        ((_GPT, "c: ALA -> PYR by GPT2", "i: ALA inhibits PKM"),
         "*(1+amount(subj_2))/(1+amount(subj_3))", (["GPT2"], ["GPT", "ALA"])),
        ((_GPT, "c: ALA -> ALB by GPT2", "d: ALB -> PYR by GPT3", "i: ALA inhibits PKM"),
         "*(1+amount(subj_2))*(1+amount(subj_3))/(1+amount(subj_4))",
         (["GPT2", "GPT3"], ["GPT", "ALA"])),
        ((_GPT, "c: ALA -> PYR by GPT2", "i: ALA activates PKM"),
         "*(1+amount(subj_2))*(1+amount(subj_3))", (["ALA", "GPT2"], ["GPT"])),
        ((_GPT, "c: ALA -> PYR by GPT2"), "*(1+amount(subj_2))*(1+amount(obj_from_0_2))",
         (["ALA", "GPT2"], ["GPT"])),
        (("b: PYR + NADH -> LAC + NAD by LDHA", "c: LAC -> PYR by LDHB", "i: LAC inhibits PKM"),
         "*(1+amount(subj_2))/(1+amount(subj_3))", (["LDHB"], ["LDHA", "LAC"])))],
    # One claim whatever makes its input anew: only what a row takes or makes itself counts.
    (("a: ACCOA -> MALCOA by ACACA", "b: ACAT1 + ACCOA -> E1", "c: E1 + ACCOA -> E2",
      "d: E2 -> ACAT1 + ACACCOA + COA", "e: E1 -> ACAT1 + ACCOA"),
     "ACCOA() >> MALCOA() @ k/(1+amount(obj_from_0_1))", (), {"inhibited_by": ["ACAT1"]}),
    # An activity the scheme leaves open, turned either way by its own steps or another's.
    *[(("a: RAF1{pS338, activity:on} -> B by E", "b: SRC activates RAF1{pS338}",
        "c: PAK1 phosphorylates RAF1 at S338", "d: PP2A dephosphorylates RAF1 at S338"),
       f"RAF1(S338='u'{off}) >> B() @ k*amount(subj_1)*amount(enz_2)/(1+amount(enz_3))", (),
       {"activated_by": ["SRC", "PAK1"], "inhibited_by": ["PP2A"]})
      for off in ("", ", activity='inactive'")],
    # What copies itself is made of itself.
    (("b: RNA -> RNA + RNA by NS5B", "a: CORE + RNA -> VIRION"),
     "CORE() >> VIRION() @ k*amount(subj)*amount(obj_from_0)", (),
     {"activated_by": ["NS5B", "RNA"]}),
])
def test_a_chain_answers_as_round_fifty_eight_found_it_should(rows, scheme, apart, verdict):
    """Round fifty-eight."""
    _answers(rows, scheme, apart, verdict)


def test_two_inputs_may_differ_in_a_partners_state_alone():
    """Each its own amount in the rate (one read KRAS{gtpbound:on} for both)."""
    text = _chain([_row(f"{name}: BRAF{{!KRAS{{gtpbound:{on}}}}} phosphorylates MAP2K1 at S218")[
        "statement"] for name, on in (("a", "on"), ("b", "off"))], "k*enz_0 + K*enz_1", scheme=(
            "sub_0(mod_0='off') >> sub_0(mod_0='on') @ k*amount(enz_0) + K*amount(enz_1)"), seeds=[
            (f"B{on}", Agent("BRAF", bound_conditions=[BoundCondition(Agent(
                "KRAS", activity=ActivityCondition("gtpbound", on)))]), 1.0)
            for on in (True, False)], text=True)
    (rate,) = re.findall(r"r1_r2_rate := (.*);", text)
    assert len({*re.findall(r"__s\d+", rate)}) == 2, rate


def test_an_enzyme_a_joint_scheme_gives_back_turns_it_once_a_species():
    """As BioNetGen runs it, and one row's scheme: a dimer once, not for each of its two."""
    text = _chain([_row(f"{name}: {name.upper()} phosphorylates S at S1")["statement"]
                   for name in "ef"], "k", lone=(_row("d: E binds E")["statement"],), text=True,
                  scheme="enz_0() + sub_0(mod_0='off') >> enz_0() + sub_0(mod_0='on') @ k")
    assert re.search(r"r1_r2_rate := r1_r2_k\*\(__s\d+ \+ __s\d+\);", text), text
