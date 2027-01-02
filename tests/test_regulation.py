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

import pandas as pd
import pysb
import numpy as np
import pytest
import sympy
from indra.statements import (
    Activation, ActivityCondition, Agent, BoundCondition, ModCondition, MutCondition,
    stmts_from_json,
)

from laws import assemble, scheme_for, to_antimony, with_scheme
from petab_mcp import mechanisms as M
from petab_mcp import influence, notation, problem_sbml, regulation
from petab_mcp.errors import MechanismError, ModelUpdateError
from petab_mcp import operations
from petab_mcp.operations import bound_rows
from petab_mcp.statements import (
    JOIN, _REACTIONS, REGULATOR_NAME, taken_and_made, with_defaults,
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
           ) -> tuple[tuple[dict, dict], list]:
    """``rows`` built with ``definitions`` written and ``seeds``, ``time`` over ``times``, each
    agent with an identifier where ``grounded``: the statements and bindings `make_changes` reads
    of them, and their emissions. Each is a row and its binding; rows given as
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
    built = M.bindings(*parsed)
    for agent in [*(a for b in built for s in b.over for a in s.real_agent_list()),
                  *(a for _, a, _ in seeds)] if grounded else ():
        _ground(agent)
    _, emissions = problem_sbml.to_antimony(built, {}, library, times=times, seeds=list(seeds))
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
    """"sorafenib inhibits RAF" folded into "RAF phosphorylates MEK" is "inhibited by sorafenib",
    signed on its net rate."""
    stmts = stmts_from_json([with_defaults(s) for s in (_SORAFENIB_RAF, _RAF_MEK)])
    library = _library([with_scheme(
        {"statement_type": "Inhibition+Phosphorylation", "policy": "fold", "rate": rate,
         "parameters": [p for p in ("k", "Ki") if p in rate]}, stmts)])
    _, (e2,) = to_antimony(
        [(s, "fold", p, None, "r1+r2") for s, p in zip(stmts, ("r1", "r2"))], {}, library
    )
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
    return to_antimony(rows, entities or {}, library, seeds=list(seeds),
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
    """A monomer nothing seeds (A and B, each made by a way of `A <-> B`)
    made the server seed it and check the chain again on its seeds alone, refusing the `K{pS9}`
    a seed declares."""
    rows, definitions = _folded(("x: D inhibits K", "p: K{pS9} phosphorylates S at S1"),
                                "k*enz/(1+subj_0)")
    iso = {"statement_type": "Conversion", "policy": "iso",
           "scheme": "obj_from() | obj_to() @ kf, kr", "parameters": ["kf", "kr"]}
    _build([*rows, ("c: A -> B", "iso")], *definitions, iso,
           seeds=[("Kp", Agent("K", mods=_P9), 1.0)])


def test_a_read_amount_may_be_seeded_from_the_conditions():
    """M, read by its role and turned by a folded row, is no
    constant a seed must not vary."""
    rows = [_row(r)["statement"] for r in ("d: X phosphorylates M at T1",
                                           "p: M{-pT1} phosphorylates E at S1")]
    _chain(rows, "k*sub_0/(1+enz_0)", seeds=[("M", Agent("M"), "dose")], targets=["dose"])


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
    to_antimony(
        [(s, "f", p, None, "a+b" if p in "ab" else "c+d") for s, p in zip(stmts, "abcd")], {},
        library)


@pytest.mark.parametrize("other, rate", [
    (("y: Y binds MEK", "q: MEK{!Y} phosphorylates Q at S1"), "k*members_0_0"),
    (("t: T increases MEK", "z: MEK is degraded", "q: MEK phosphorylates Q at S1"), "k*subj_0")])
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
        to_antimony(
            [(stmts_from_json([with_defaults({"type": "PopulationTransition",
                                              "source": {"name": "A"},
                                              "target": {"name": "B"}})])[0],
              "mass_action", "conv", {"k": "kk*__s1"})], {}, library)


def test_a_rate_reading_what_its_steps_make_on_the_way_is_refused():
    """Given how much there is of B of A -> B -> C, A -> B changes nothing."""
    with pytest.raises(MechanismError, match=r"much B there is, .*rows \['r1'\] change"):
        _chain([_A_B, _B_C], "k*obj_to_0_0")


def test_what_only_folded_rows_name_is_no_species():
    """B of A -> B -> C is formed nowhere, so it is not seeded to sit inert."""
    library = _library([{"statement_type": "Conversion+Conversion", "policy": "fold",
                         "scheme": "obj_from_0() >> obj_to_1() @ k", "parameters": ["k"]}])
    stmts = stmts_from_json([with_defaults(c) for c in (_A_B, _B_C)])
    antimony, _ = to_antimony(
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
        to_antimony(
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
    model, emissions = assemble(rows, {}, library)
    problem_sbml._seed(model, list(model.monomers))
    for i, cp in enumerate(_reactants_in_full(model)):
        import pysb

        amount = pysb.Parameter(f"__given{i}", 1.0, _export=False)
        model.add_component(amount)
        model.add_initial(pysb.Initial(cp, amount, _export=False))
    problem_sbml._expand(model)
    rate_ = regulation.net_rate(model, emissions[0].rules, stmt)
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
    signed, failed = regulation.resign(record, _Problem([_parameter("x0_p_k", 1e-3, 1e3)]))
    assert failed == ["x0+p"] and signed["regulator_check_failures"] == 1
    assert _last(signed)["derived"] == {"inhibited_by_0": "modulated_by"}
    said = regulator_warning(signed, None, failed)
    assert said == ("`x0+p`: the server failed checking its regulators (a bug of its own, logged), "
                    "so they claim no direction until a later edit checks them; its mechanism "
                    "needs no change for this.")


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


def test_all_of_an_agent_is_unsigned_beside_a_form_of_it_that_does_the_opposite():
    """review of #128, b_overlap: D phosphorylated, which activates A, is one of the D in all its
    forms that inhibit it, so more D is more of both."""
    *_, emission = _build(
        [("k: K phosphorylates D at S10", "indra_default"),
         _regulated("r: A becomes B", "two", "A", ("activated", "D{pS10}"), ("inhibited", "D"))],
        _flow("k*(1 + subj_0)/(1 + 2*subj_1)", "k", policy="two"),
    )
    assert {k: [x["name"] for x in v] for k, v in emission.implied.items()} == {
        "activated_by": ["D"], "modulated_by": ["D"]}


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

    (statements, bindings), emissions = _built(rows, *definitions)
    return {"rows": [{"prefix": p, "statement": s} for p, s in statements.items()],
            "bindings": {e.prefix: bindings[e.prefix] | {"emission": asdict(e)}
                         for e in emissions}}


def _last(record: dict) -> dict:
    """The emission of the last of ``record``'s bindings."""
    return [*record["bindings"].values()][-1]["emission"]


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
    signed, failed = regulation.resign(record, problem)
    assert failed == []
    assert _last(signed)["derived"] == derived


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
        signed, _ = regulation.resign(record, problem)
        assert _last(signed)["derived"] == derived


def test_a_stored_net_rate_reads_back_as_it_was_built():
    record = _record([_phospho(("inhibited", "I"))], _rate("kc/(1 + subj/Ki)", "kc", "Ki"))
    rate = regulation.restored(_last(record)["rate"])
    assert regulation.direction(rate, "inhibited_by_0") == -1
    assert set(rate.parameters.values()) == {"x0_p_kc", "x0_p_Ki"}


def test_a_net_rate_that_does_not_read_back_claims_no_direction_and_is_counted():
    """A sign that breaks is no crash: the regulator is recorded as modulated, the row counted."""
    record = _record([_conv("inh", "inhibited")],
                     _flow("k*K/(K + subj)", "k", "K", policy="inh"))
    readable = _last(record)["rate"]["J"]
    _last(record)["rate"]["J"] = "p0*("
    signed, failed = regulation.resign(record, _Problem([_parameter("x0_conv_k", 1e-3, 1e3)]))
    assert failed == ["x0+conv"]
    assert _last(signed)["derived"] == {"inhibited_by_0": "modulated_by"}
    assert signed["regulator_check_failures"] == 1
    # The count is the version's own: signed again cleanly, it is gone.
    _last(signed)["rate"]["J"] = readable
    again, failed = regulation.resign(signed, _Problem([_parameter("x0_conv_k", 1e-3, 1e3)]))
    assert failed == [] and "regulator_check_failures" not in again
    assert _last(again)["derived"] == {}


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
    signed, _ = regulation.resign(record, problem)
    assert _last(signed)["derived"] == {"activated_by_0": "modulated_by"}


def test_the_warning_says_when_a_kind_is_back():
    """review of #128: a bound edit that brought back the kind implied said nothing."""
    from petab_mcp.operations import regulator_warning

    signed = _record([_conv("lin")],
                     _flow("k*(1 + a*subj)", "k", "a", policy="lin"))
    earlier = json.loads(json.dumps(signed))
    _last(earlier)["derived"] = {"activated_by_0": "modulated_by"}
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


@pytest.mark.parametrize("n, derived", [(0.0, {"activated_by_0": "modulated_by"}), (2.0, {})])
def test_an_exponent_fixed_at_0_shows_no_direction(n, derived):
    """`C^0.0`, as sympy keeps it, rose with C; it is 1."""
    record = _record([_conv("hill")], _flow("k*(1 + subj^n)", "k", "n", policy="hill"))
    signed, failed = regulation.resign(record, _fixed("x0_conv_n", n))
    assert failed == []
    assert _last(signed)["derived"] == derived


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


# ------------------------------------------------------------------------------- chains
def _signed(rows, definition, problem) -> dict:
    record = _record(rows, definition)
    signed, failed = regulation.resign(record, problem)
    assert failed == []
    return _last(signed)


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


def _on(rate: str, **bounds) -> dict:
    """What is recorded of an input X said to activate the net rate ``rate``, each other name a
    parameter: `k` and `h` positive, the others within ``bounds``, a row of :func:`_parameter`, or,
    a list, a condition input set to those values."""
    names = {n: {"parameter": n, "nonnegative": n == "gate"} for n in {"k", "h", *bounds}} | {
        "X": {"amount": "X", "nonnegative": True}}
    emission = {"implied": {"activated_by": [{}]}, "rate": {
        "J": rate, "names": names, "regulators": {"activated_by_0": ["X"]}}}
    given = {"k": (1e-3, 1e3), "h": (0.1, 10)} | bounds
    problem = _Problem(
        [_parameter(n, *at) if isinstance(at, tuple) else at
         for n, at in given.items() if not isinstance(at, list)],
        [{"conditionId": f"c{v}", "targetId": n, "targetValue": v}
         for n, at in given.items() if isinstance(at, list) for v in at],
        values={n: at[0] for n, at in given.items() if isinstance(at, list)})
    signed, failed = regulation.resign({"bindings": {"r": {"emission": emission}}}, problem)
    assert not failed
    return _last(signed)


@pytest.mark.parametrize("rate, bounds, ill_posed", [
    # The upper end of a range is a value of it.
    ("k*X/(1 - e)", {"e": (0, 0.99)}, False),
    ("k*X/(1 - e)", {"e": (0, 1)}, True),
    ("k*X/(1 - e)", {"e": (0, 1.01)}, True),
    ("k*X/(1 - e)", {"e": _parameter("e", 1e-3, 1, scale="log10")}, True),
    ("k*X/(1 - e)", {"e": _parameter("e", 0, 1, estimate=0, nominal=1)}, True),
    ("k*X/(1 - e)", {"e": _parameter("e", 0, 1, estimate=0, nominal=0.5)}, False),
    ("k*X/(1 - e)", {"e": (0.5, 0.5)}, False),
    ("k*X/(1 - e)^h", {"e": (0, 1)}, True),
    ("k*X*(1 - e)^b", {"e": (0, 1), "b": (-1, -0.5)}, True),
    ("-k*X*log(1 - e)", {"e": (0, 1)}, True),
    ("k*X*(1 - e)/(1 - e^2)", {"e": (0, 1)}, True),  # 0/0 there, though 1/2 beside it
    ("k*X/(1 - e*f)", {"e": (0, 1), "f": (0, 1)}, True),
    ("k*X/(1 - e*f)", {"e": (0, 1), "f": (0, 0.5)}, False),
    ("k*X/(1 - e - f)", {"e": (0, 0.7), "f": (0, 0.3)}, True),  # 6e-17 in floats
    # So is the lower.
    ("k*X/e", {"e": (0, 1)}, True),
    ("k*X/e", {"e": (0.01, 1)}, False),
    ("-k*X*log(e)", {"e": (0, 1)}, True),
    ("k*X*e^(-h)", {"e": (0, 1)}, True),
    ("k*X^b", {"b": (-1, 1)}, True),  # X is 0 too
    # A pole inside, whichever side of it the ends are.
    ("k*X/(e - 1/2)^2", {"e": (0, 1)}, True),
    ("k*X/(1 - 2*e)", {"e": (0, 1)}, True),
    # What only reaches 0, or never does.
    ("k*X*e", {"e": (0, 1)}, False),
    ("k*X*(1 - e)", {"e": (0, 1)}, False),
    ("k*X*(1 - e)^h", {"e": (0, 1)}, False),
    ("k*X*(1 - e)/(2 - e)", {"e": (0, 1)}, False),
    ("k*X^h", {}, False),
    ("k*X/(K*(1 - e) + L*e + X)", {"e": (1e-3, 1), "K": (1e-3, 1e3), "L": (1e-3, 1e3)}, False),
    ("k*X/(K - e)", {"e": (0, 1), "K": (2, 3)}, False),
    ("k*Piecewise((0, e >= 1), (X/(1 - e), True))", {"e": (0, 1)}, False),
    ("k*X/(1/(1 - e) + 1/K)", {"e": (0, 1), "K": (1e-3, 1e3)}, False),
    # No upper end: an amount, a parameter unbounded above.
    ("k*X/(K + X)", {"K": (1e-3, float("inf"))}, False),
    ("k*X/(10 - K)", {"K": (1e-3, float("inf"))}, True),
])
def test_a_rate_is_well_posed_at_the_ends_of_its_ranges(rate, bounds, ill_posed):
    """`k*(1 + X)/(1 - e)` over e in [0, 1] was signed, though it divides by 0 at 1: a range was
    written as one that never comes to its upper end."""
    emission = _on(rate, **bounds)
    assert emission["rate"].get("ill_posed", False) is bool(emission["derived"]) is ill_posed


@pytest.mark.parametrize("gate", [[0.0, 1.0], (0.0, 1.0)])
@pytest.mark.parametrize("rate, derived", [
    ("k*(1 + X*Piecewise((0, gate < 1), (1, True)))", {}),
    ("k*(1 + X*Piecewise((1, gate < 1), (0, True)))", {}),
    ("k*Piecewise((X, gate < 1), (1/(1 + X), True))", {"activated_by_0": "modulated_by"}),
    ("k*Piecewise((X, gate >= 1), (1/(1 + X), True))", {"activated_by_0": "modulated_by"}),
    ("k*Piecewise((X, gate < 1), (1 - X, True))", {"activated_by_0": "modulated_by"}),
    ("k*Piecewise((X, gate < 2), (1/(1 + X), True))", {}),
])
def test_a_gate_that_switches_at_the_end_of_its_range_is_read_there(rate, derived, gate):
    """An input a dose of 1 turns on was read, doses 0 and 1, as changing nothing, and one it turns
    round as activating: `gate < 1` was decided on a range that never comes to its upper end."""
    assert _on(rate, gate=gate)["derived"] == derived


def test_points_read_against_a_direction_but_for_rounding(monkeypatch):
    """A direction the points read against is not taken, one only rounding reads against is: X^3
    written as a difference of near-equal terms falls in floats, and never to 50 digits."""
    k, K, X = sympy.symbols("k K X", positive=True)
    turns = regulation.Sampled(k * X / (K + X)**2, {})
    assert [turns.against(X, way) for way in (1, -1, 0)] == [{-1}, {1}, {1, -1}]
    assert turns.against(k, 1) == set()
    cube = regulation.Sampled((X + K)**3 - K**3 - 3*K**2*X - 3*K*X**2, {})
    assert cube.against(X, 1) == set()
    monkeypatch.setattr(regulation, "_precise_way", lambda *_: -1)
    assert cube.against(X, 1) == {-1}


def test_a_bound_brought_to_a_pole_and_back_is_told():
    from petab_mcp.operations import regulator_warning

    record = _record([(("x: X activates K", "p: K phosphorylates S at S1"), "fold")],
                     _scheme("Phosphorylation",
                             "S(S1='u') >> S(S1='p') @ k*(1 + amount(subj_0))/(1 - e)",
                             "k", "e", policy="fold"))
    for high, derived in ((0.99, {}), (1.0, {"activated_by_0": "modulated_by"}), (0.99, {})):
        before, (record, failed) = record, regulation.resign(record, _Problem(
            [_parameter("x_p_k", 0.01, 10), _parameter("x_p_e", 0.0, high)]))
        assert not failed and _last(record)["derived"] == derived
        said = regulator_warning(record, before) or ""
        assert ("divide by zero" in said) is bool(derived)
    assert "shows `activated by X` again" in said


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
    (("u: U is a GAP for E", "p: E{gtpbound:on} phosphorylates S at S1"), "k*ras*(1+gap_0/K)",
     r"inhibited by U`.*`k/\(1 \+ amount\(gap\)/K\)`\)"),
    # An enzyme going round the reaction drives it.
    (("a: N + S -> NS", "p: NS -> N + B"), "k/(1+obj_from_0_0/K)",
     r"activated by N`.*never rises as N rises"),
    # What else the rate could read for it to do that is named first, where there is such a thing.
    (("a: AKT phosphorylates FOXO at T24", "m: FOXO{-pT24} moves from cytoplasm to nucleus",
      "t: FOXO{@nucleus} increases G"), "k*agent_1/(1+enz_0/K)",
     r"given what else its rate reads, AKT raises .*never rises as AKT rises\. Read FOXO "
     r"\(`sub`\) in place of FOXO\{-pT24\}, or rewrite it so it rises"),
    (("a: IKK phosphorylates IKB{@cytoplasm} at S32", "b: IKB{-pS32} binds NFKB",
      "c: NFKB{~IKB} moves from cytoplasm to nucleus"), "k*enz/(1+members_0_1/K)",
     r"IKK lowers .*\. Leave IKB\{-pS32\} out of the rate, or rewrite it so it falls"),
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
    """Row c needs the C row a makes, so a is no way back of b."""
    rows = "a: E -> C by K1", "b: C -> E", "c: C -> B by K1", "z: A -> P by K3"
    stmts = stmts_from_json([with_defaults(_row(row)["statement"]) for row in rows])
    net = influence.reactions(tuple(stmts))
    assert net.ways_back(net.taken([]), {len(rows) - 1}) == {1: {0}}


def test_the_least_rows_of_a_loop_turn_back():
    """Two sites, each marked and cleared; no phosphatase of one turns back the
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
    assert _kinds(_end(built(f"{free} >> {bound}", "k"))) == {}
    with pytest.raises(MechanismError, match="reads EGF, which counts both the EGF{~EGFR} .* and"):
        built(f"{free} >> {bound}")
    held = "members_1_0(Y1068='u') >> members_1_0(Y1068='p')"
    assert _kinds(_end(built(held))) == {"activated_by": ["EGF"]}
    with pytest.raises(MechanismError, match=(
            r"not its rows' reactions added up: the nearest they come is "
            r"`EGFR\{-pY1068, !EGF\} -> EGFR\{pY1068, !EGF\}`")):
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
    return next(e for e in emissions if e.joint)


_J = ("j: J phosphorylates S at S5",)


@pytest.mark.parametrize("form, read, beside", [
    ("S{pS5}", "obj_from_1", ()), ("S{pS5}", "obj_from_1", _J), ("S{pS5, -pS1}", "subj_0", _J),
    *((form, read, beside) for form, read in (("S{-pS5}", "obj_from_1"),
                                              ("S{-pS5, -pS1}", "subj_0")) for beside in ((), _J)),
    ("S{pS5, @nucleus}", "obj_from_1", ()), ("S{mut:V600E}", "obj_from_1", ())])
def test_an_inhibitor_is_held_to_the_rate_in_whatever_form_it_is_written_or_read(
        form, read, beside):
    """What covers a row is what the rate is checked against, by whatever amount it reads."""
    record = _record([((f"y: {form} inhibits K", "p: S{-pS1} -> S{pS1} by K"), "fold"),
                      *((row, "indra_default") for row in beside)],
                     _scheme("Conversion", f"S(S1='u') >> S(S1='p') @ k*(1+amount({read}))",
                             "k", policy="fold"))
    signed, failed = regulation.resign(record, _Problem([_parameter("y_p_k", .01, 10)]))
    assert not failed
    with pytest.raises(MechanismError, match="lowers its reaction"):
        operations.refuse_reversed_chains(signed)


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
        # A molecule the forms of which a step and the last row's way merge is
        # written in none of the states they differ in.
        (["j: S{pS5} -> P by J", "p: S -> P by K", "z: P -> Z"],
         "S() >> Z()"),
        (["r1: M{-pS5} -> M{pS5}", "r2: J phosphorylates M{pS5} at S1"],
         "M(S5='u', S1='u') >> M(S5='p', S1='p')"),
        # A second source of a molecule made in a state: made so.
        (["r1: T increases S{pT2}", "r2: K increases S{pT2}"],
         "None >> S(T2='p')", "k*subj_0"),
        (["r1: T increases S{activity:on}", "r2: K increases S{activity:on}"],
         "None >> S(activity='active')", "k*subj_0"),
        # A source whose product a control row turns on before the last takes it.
        (["r1: Q becomes S{activity:off}", "r2: P activates S", "r3: S{activity:on} becomes L"],
         "Q() >> L()", "k*subj"),
        # A molecule made again in the state a step took it in goes round, out of the composite;
        # so does an enzyme taken and given back by two steps.
        (["r1: EI phosphorylates HPR at H15", "r2: HPR{pH15} + GLC -> C", "r3: C -> HPR + G6P"],
         "GLC() >> G6P()"),
        (["r1: S moves from cytoplasm to nucleus", "r2: S{@nucleus} -> W", "r3: W -> S + P"],
         "None >> P()"),
        (["r1: E{pS1} + S -> ES", "r2: ES -> E{pS1} + P", "r3: P -> R"], "S() >> R()"),
        (["r1: E + S -> ES", "r2: ES -> E + P", "r3: P -> Q by F"], "S() >> Q()"),
        # A complex used up whole, a partner its row names let go, a bond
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
        # A state made is taken unmade, whichever way the conversion is written.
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
    model, _ = M.assemble([M.Binding(JOIN.join(prefixes), tuple(stmts), "fold")], {}, library)
    assert [str(r.rule_expression) for r in model.rules] == [rule]


@pytest.mark.parametrize("rows, law, rule, kinds", [
    # LATS1 phosphorylates the YAP1 that 14-3-3 then holds; composed into the
    # move it keeps YAP1 from, it moved YAP1{pS127}, its own inhibited form, which moves as fast.
    (["a: LATS1 phosphorylates YAP1 at S127", "b: YWHAB binds YAP1{pS127}",
      "c: YAP1{~YWHAB} moves from cytoplasm to nucleus"], "k/(1+enz_0/K)/(1+members_0_1/K)",
     "YAP1(ywhab=None, loc='cytoplasm') >> YAP1(ywhab=None, loc='nucleus')",
     {"modulated_by": ["LATS1"], "inhibited_by": ["YWHAB"]}),
    # The nuclear S binds J; the last row takes S where it was before its move.
    (["a: S{-pS1} moves from cytoplasm to nucleus", "b: S{@nucleus} binds J",
      "c: J{!S} phosphorylates S{@cytoplasm} at S1"], "k*agent_0",
     "S(S1='u', loc='cytoplasm') >> S(S1='p', loc='cytoplasm')", {}),
    # The last row keeps the state it asks for, which P only gives back.
    (["a: K phosphorylates S at S1", "b: P dephosphorylates S at S1", "c: S{-pS1} is degraded"],
     "k*enz_1/(1+enz_0/K)", "S() >> None",
     {"inhibited_by": ["K"], "activated_by": ["P"]}),
])
def test_a_row_feeding_the_reaction_nothing_it_takes_is_no_step_of_it(rows, law, rule, kinds):
    _, (definition,) = _folded(tuple(rows), law)
    types = JOIN.join(_row(r)["statement"]["type"] for r in rows)
    stmts = stmts_from_json([with_defaults(_row(r)["statement"]) for r in rows])
    library = _library([
        with_scheme(definition | {"statement_type": types}, stmts)])
    model, emissions = M.assemble([M.Binding("a+b+c", tuple(stmts), "fold")], {}, library)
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


def test_a_seed_of_what_a_folded_row_turns_and_the_rate_reads_is_its_amount():
    """M, its mark folded into the rate reading it, starts at its seed."""
    rows = [_row(r)["statement"] for r in ("d: X phosphorylates M at T1",
                                           "p: M{-pT1} phosphorylates E at S1")]
    _chain(rows, "k*sub_0/(1+enz_0)", seeds=[("M", Agent("M"), 1.0), ("X", Agent("X"), 1.0)])


def test_a_seed_of_a_catalyst_its_own_rate_reads_is_its_amount():
    """A, read by the rate, is seeded, though it starts in the form the phosphatase step folds."""
    _chain([{"type": "Dephosphorylation", "enz": {"name": "D"}, "sub": {"name": "A"},
             "residue": "S", "position": "1"},
            {"type": "Phosphorylation", "enz": Agent("A", mods=[ModCondition(
                "phosphorylation", "S", "1", False)]).to_json(), "sub": {"name": "S"},
             "residue": "S", "position": "1"}], "k*enz_0*sub_0",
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




def test_act_on_a_gef_or_gaps_target_is_its_gtpbound():
    """A scheme's `act` on a GEF's `ras` turns gtpbound, the state the GEF claims."""
    end = _build([("g: D is a GEF for N", "written")],
                 _scheme("Gef", "gef() + ras(act='inactive') >> gef() + ras(act='active') @ k",
                         "k"))[-1]
    assert end.rules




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




def test_a_chain_through_a_mutant_composes():
    mut = [{"residue_from": "V", "position": "600", "residue_to": "E"}]
    end = _end(_chain([
        {"type": "Phosphorylation", "enz": {"name": "K"}, "sub": {"name": "A", "mutations": mut},
         "residue": "S", "position": "1"},
        {"type": "DecreaseAmount", "obj": {"name": "A", "mutations": mut, "mods": [
            {"mod_type": "phosphorylation", "residue": "S", "position": "1", "is_modified": True}]}}],
        "k*enz_0", seeds=[("A0", Agent("A", mutations=[MutCondition("600", "V", "E")]), 1.0)]))
    assert _kinds(end) == {"activated_by": ["K"]}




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

    record = _record([(("x: S{-pY1} inhibits E", "r: E phosphorylates S at Y1"), "fold")],
                     _rate_of("Phosphorylation", "k*exp(-a*subj)", "k", "a"))
    refuse_reversed_chains(regulation.resign(record, _Problem([_parameter("x_r_a", 1e-3, 1.0)]))[0])
    signed, failed = regulation.resign(record, _Problem([_parameter("x_r_a", -1.0, -0.01)]))
    assert failed == []
    with pytest.raises(MechanismError, match=r"by row 'x', S\{-pY1\} lowers its reaction, but "
                                             r"its net rate rises as S\{-pY1\} rises"):
        refuse_reversed_chains(signed)


def test_a_chain_reaction_is_refused_on_the_versions_bounds_alone():
    """A rate read of the A activating E, `k*A^-a`, rises with it, mass action's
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
    """With `K{!X}` seeded and no rule binding it, the binding's own model left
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

    record = _record([(("x: S{-pY1} inhibits E", "r: E phosphorylates S at Y1"), "fold")],
                     _rate_of("Phosphorylation", "k*subj/(K + subj^2)", "k", "K"))
    signed, _ = regulation.resign(record, _Problem([_parameter("x_r_K", 1e-3, 1e3)]))
    assert "its net rate cannot be shown to move one way as S{-pY1} rises" in (
        regulator_warning(signed, None))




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

    rows = [(("x: S{-pY1} inhibits E", "r: E phosphorylates S at Y1"), "fold")]
    definition = _rate_of("Phosphorylation", "k*subj/(K + subj^2)", "k", "K")
    problem = _Problem([_parameter("x_r_K", 1e-3, 1e3)])
    before = regulation.resign(_record(rows, definition), problem)[0]
    after = regulation.resign(_record([*rows, ("b: S binds X", "indra_default")], definition),
                              problem)[0]
    assert regulator_warning(after, None).count("cannot be shown") == 1
    assert regulator_warning(after, before) is None


def test_a_removal_of_a_form_a_folded_row_makes_is_signed_on_the_reaction_built():
    """`X{activity:on} is degraded` after `U activates X` builds `X() >> None`, but
    its claim read the active form, which never exists, so U went unsigned: it is read as built."""
    rows = [(("x: U activates X", "r2: X{activity:on} is degraded"), "fold")]
    assert _end(_build(rows, _rate_of("DecreaseAmount", "k*subj_0/(K + subj_0)", "k", "K"))
                ).derived == {}
    assert _end(_build(rows, _rate_of("DecreaseAmount", "k/(1 + subj_0/K)", "k", "K"))
                ).derived == {"activated_by_0": "inhibited_by"}




def test_a_transphosphorylation_without_its_bond_is_told_to_write_it():
    from petab_mcp.statements import problems

    assert problems(notation.parse("u: U transphosphorylates at Y6")["statement"]) == [
        "a transphosphorylation phosphorylates the partner its enzyme is bound to: write the bond "
        "(`U{!U} transphosphorylates`, a dimer)"]
