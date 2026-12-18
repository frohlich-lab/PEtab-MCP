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
import pytest
import sympy
from indra.statements import (
    Activation, Agent, BoundCondition, ModCondition, MutCondition, stmts_from_json,
)

from petab_mcp import mechanisms as M
from petab_mcp import influence, notation, problem_sbml, regulation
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


def _built(rows: list, *definitions: dict, times=None, seeds=()) -> tuple[list[dict], list]:
    """``rows`` built with ``definitions`` written and ``seeds``, ``time`` over ``times``: the rows
    as `make_changes` reads them, and their emissions. Each is a row and its binding; rows given as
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
    library = _library(definitions)
    parsed = bound_rows(lines, bindings, library)
    for row in parsed:
        row["statement"] = with_defaults(row["statement"])
    stmts = stmts_from_json([row["statement"] for row in parsed])
    _, emissions = problem_sbml.to_antimony(
        [(s, row["policy"], row["prefix"], row.get("parameters"), row.get("joint"))
         for s, row in zip(stmts, parsed)],
        {}, library, times=times, seeds=list(seeds),
    )
    return parsed, emissions


def _build(rows: list, *definitions: dict, times=None, seeds=()):
    """:func:`_built`'s emissions, one moving against its chain with what its reaction takes refused,
    as `make_changes` refuses it on a version's bounds (`operations.refuse_reversed_chains`)."""
    emissions = _built(rows, *definitions, times=times, seeds=seeds)[1]
    for reading in (r for e in emissions for r in (e.rate or {}).get("coefficients", ())):
        if reading["way"] == -reading["want"]:
            raise MechanismError(regulation.against(reading))
    return emissions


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


#: D phosphorylating MEK and dephosphorylating it again before MEK phosphorylates ERK: it makes the
#: catalyst and takes it away, so the chain implies `modulated by D`, read as `enz_0`.
_MODULATED = (("a: D phosphorylates MEK at S218", "b: D dephosphorylates MEK at S218",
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
    """A row acting as PTEN phosphorylated where nothing phosphorylates PTEN never fires: the model
    holds no such PTEN."""
    with pytest.raises(MechanismError, match=r"row 'x0' needs `PTEN\{pS380\}`, which no row that "
                       r"fires forms and nothing seeds.* Add the row that forms it"):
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
           seeds=(), text=False, targets=()):
    """``stmts`` as rows r1, r2... under one joint binding of a written ``rate``, each of ``lone``
    a row bound alone after them, built by `make_changes`'s builder with ``seeds`` and the
    condition ``targets``: the emissions, or the Antimony where ``text``."""
    stype = JOIN.join(s["type"] for s in stmts)
    library = _library([{"statement_type": stype, "policy": "fold", "rate": rate,
                         "parameters": [p for p in ("k", "K") if p in rate],
                         **({"based_on": based_on} if based_on else {})}])
    parsed = stmts_from_json([with_defaults(s) for s in [*stmts, *lone]])
    key = JOIN.join(f"r{i + 1}" for i in range(len(stmts)))
    rows = [(s, "fold", f"r{i + 1}", None, key) for i, s in enumerate(parsed[:len(stmts)])]
    rows += [(s, "indra_default", f"l{i + 1}") for i, s in enumerate(parsed[len(stmts):])]
    return problem_sbml.to_antimony(rows, entities or {}, library, seeds=list(seeds),
                                    targets=frozenset(targets))[0 if text else 1]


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
        # E folded out of A -> B, read nowhere, is a constant: no readout may hold it, nor a seed
        # the conditions set.
        ({"entities": {"obsE": Agent("E")}},
         r"folds `E` out of its reaction, read nowhere, .* but species 'obsE' reads it"),
        ({"seeds": [("E", Agent("E"), "2*dose + e0")], "targets": ["dose"]},
         r"folds `E` out of its reaction, read nowhere, .* but seed 'E' starts it at what the "
         r"conditions set\. Read it in the rate by its role, or bind the rows apart"),
    ],
)
def test_a_catalyst_folded_out_and_read_nowhere_is_neither_varied_nor_read(extra, match):
    with pytest.raises(MechanismError, match=match):
        _chain(_ACT_CONV, "k", **extra)


_P9 = [ModCondition("phosphorylation", "S", "9")]


@pytest.mark.parametrize("enzyme, seeds, builds", [
    ("K", [("K", Agent("K"), 1.0)], True),
    ("K", [("K", Agent("K"), "2*k0")], True),  # a parameter, one amount in every condition
    ("K", [("K", Agent("K", mutations=[MutCondition("600", "V", "E")]), 1.0)], True),
    ("K{-pS9}", [("K", Agent("K"), 1.0)], True),
    ("K{-pS9}", [("K", Agent("K"), 1.0), ("Kp", Agent("K", mods=_P9), 1.0)], True),
    ("K{-pS9}", [("Kp", Agent("K", mods=_P9), 1.0)], False),
    ("K{~X}", [("K", Agent("K"), 1.0)], True),
    ("K{~X}", [("XK", Agent("X", bound_conditions=[BoundCondition(Agent("K"))]), 1.0)], False),
])
def test_an_enzyme_folded_out_and_read_nowhere_may_be_seeded_as_its_row_takes_it(
        enzyme, seeds, builds):
    """K acts on W too, so it is in the model at one amount, which `k` absorbs, whoever states it:
    seeded, or started by the server."""
    rows = [_row(r)["statement"] for r in ("x: D inhibits K", f"p: {enzyme} phosphorylates S at S1")]
    other = _row("q: K phosphorylates W at S1")["statement"]
    with nullcontext() if builds else pytest.raises(
            MechanismError, match="starts it in a form its rows do not take"):
        _chain(rows, "k/(1+subj_0)", lone=(other,), seeds=seeds, targets=["dose"])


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


def test_an_intermediate_folded_out_is_seeded_as_the_row_making_it_takes_it():
    """RAF phosphorylating MEK{-pS5} alone makes nothing of a MEK seeded as MEK{pS5}, unless a row
    of the chain takes that off."""
    rows = [_row(r)["statement"] for r in (
        "p: P dephosphorylates MEK at S5", "r: RAF phosphorylates MEK{-pS5} at S218",
        "m: MEK{pS218} phosphorylates ERK at T185")]
    seeds = [("MEK", Agent("MEK", mods=[ModCondition("phosphorylation", "S", "5")]), 1.0)]
    with pytest.raises(MechanismError, match="seed 'MEK' starts it in a form its rows do not take"):
        _chain(rows[1:], "k*enz_0", seeds=seeds)
    _chain(rows, "k*enz_0*enz_1", seeds=seeds)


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


def test_a_joint_scheme_reads_no_input_that_takes_part_and_each_a_folded_row_only_takes():
    """ERK, which MEK phosphorylates, takes part in the reaction, so it is no input; RAF, which a
    folded row inhibits but makes in no state another row asks of it, is one."""
    erk = _scheme_chain(["x: ERK inhibits MEK", "p: MEK phosphorylates ERK at T202"],
                        "enz() + sub(mod_1='off') >> enz() + sub(mod_1='on') @ kc/(1 + amount(subj))",
                        "kc")
    assert (erk.implied, erk.regulator_molecules) == ({}, ())
    rows = ["x: D inhibits RAF", "r: RAF phosphorylates MEK at S218", "p: MEK phosphorylates ERK at T202"]
    scheme = "sub_1() + sub_2(mod_2='off') >> sub_1() + sub_2(mod_2='on') @ kc{}/(1 + amount(subj))"
    with pytest.raises(MechanismError, match=r"its subject RAF an input of it, but the scheme reads "
                                             r"RAF nowhere"):
        _scheme_chain(rows, scheme.format(""), "kc")
    raf = _scheme_chain(rows, scheme.format("*amount(enz_1)"), "kc")
    assert {k: [a["name"] for a in v] for k, v in raf.implied.items()} == {
        "inhibited_by": ["D"], "activated_by": ["RAF"]}


def test_a_joint_scheme_reads_its_input_only_as_its_row_writes_it():
    with pytest.raises(MechanismError, match=r"`C` writes S1 'u', but its row writes C with S1 "
                                             r"'p'"):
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
    with pytest.raises(MechanismError, match=r"its scheme makes the claim of row 'r2' alone, but "
                                             r"row 'r1' feeds it as a step"):
        _scheme_chain(["r1: C -> D + E", "r2: D -> X"], "obj_from_1() >> obj_to_1() @ k", "k")
    with pytest.raises(MechanismError, match=r"row 'r1' is folded into the reaction of the row joined "
                                             r"last, .* it has no subject to read"):
        _scheme_chain(["r1: E is degraded", "r2: S -> P by E"],
                      "subj_1() + obj_from_0_1() >> subj_1() + obj_to_0_1() @ k", "k")
    with pytest.raises(MechanismError, match=r"its subject S taking part in it, but the scheme "
                                             r"reads S nowhere, nor binds it where the reaction "
                                             r"cannot run"):
        _scheme_chain(["x: S inhibits C", "p: S -> T by C"],
                      "subj_1() + obj_from_1() >> subj_1() + obj_to_1() @ k", "k")


@pytest.mark.parametrize(
    "rows, scheme, parameters, extra, match",
    [
        # A, which the reaction takes, read so its rate rises with the A inhibiting E.
        (("r1: A inhibits E", "r2: A -> B by E"),
         "subj_1() + obj_from_0_1() >> subj_1() + obj_to_0_1() @ k*amount(subj_0)", ("k",), (),
         r"by row 'r1', A lowers the reaction of row 'r2', but its net rate rises "
         r"as A rises, beside what mass action does"),
        # H's own phosphorylation, then its inhibition of A, both folded with H read nowhere.
        (("r1: H autophosphorylates at S40", "r2: H inhibits A", "r3: A -> B by D"),
         "subj_2() + obj_from_0_2() >> subj_2() + obj_to_0_2() @ k", ("k",), (),
         r"row 'r1' is folded into the reaction of the row joined last, .* the scheme reads H "
         r"nowhere"),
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
        # S, which the reaction takes, sequestering its catalyst: read as a molecule it binds.
        (("x: S inhibits C", "p: S -> T by C"),
         "subj_0(subj_1=None) + subj_1(subj_0=None) | subj_0(subj_1=1) % subj_1(subj_0=1) "
         "@ kon, koff\n"
         "subj_1(subj_0=None) + obj_from_0_1() >> subj_1(subj_0=None) + obj_to_0_1() @ k",
         ("kon", "koff", "k")),
    ],
)
def test_a_joint_scheme_builds_where_each_row_leaves_its_claimed_effect(rows, scheme, parameters):
    end = _row(rows[-1])["statement"]["type"]
    _build([(tuple(rows), "joint")], _scheme(end, scheme, *parameters, policy="joint"))


def test_a_rate_reading_what_its_chain_folds_away_reads_nothing():
    """B of A -> B -> C is formed nowhere, nor seeded: a rate reading it reads 0 throughout."""
    with pytest.raises(MechanismError, match=r"its rate reads `amount\(B\(\)\)`, which its "
                                             r"binding folds away"):
        _chain([_A_B, _B_C], "k*obj_to_0_0")
    # MEK{pS218}, which the rows write `S218=('p', WILD)`.
    rows, definitions = _joint(
        ("a: RAF phosphorylates MEK at S218", "m: MEK{pS218} phosphorylates ERK at T185"),
        "sub_1(mod_1='off') >> sub_1(mod_1='on') @ k*amount(enz_0)*amount(enz_1)", ("k",))
    with pytest.raises(MechanismError, match=r"row 'm': its rate reads `amount\(enz_1\)`, which "
                                             r"its binding folds away"):
        _build(rows, *definitions)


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
    with pytest.raises(MechanismError, match=r"row 'r1' needs `sorafenib\{pS1\}`, which no row "
                       r"that fires forms"):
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
    neither moves J alone, whatever either rate does on its own. D inhibiting the A that D
    phosphorylated activates lowers it."""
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
    signed = {"activated_by_0": "modulated_by", "activated_by_1": "modulated_by"}
    for inhibition, derived in [
        # 1 - rho2*X/(H2 + X) turns negative for rho2 > 1, and J with it: no input of it is given a
        # direction.
        ("*(1 - rho2*amount(subj_0)/(H2 + amount(subj_0)))",
         signed | {"inhibited_by_0": "modulated_by", "inhibited_by_1": "modulated_by"}),
        # Kept positive, J falls with S2 and S5, each only in the denominator; S3 and S4, in the
        # numerator and the denominator both, are unsigned.
        ("/(1 + rho2*amount(subj_0)/(H2 + amount(subj_0)))", signed),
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
    assert said.startswith("`p`: the paths through `x0` give `inhibited by I`, but its "
                           "mechanism has no one net rate to show a direction on (it changes ")
    assert "two reactions, with no one net rate), so it reads as `modulated by I`" in said
    assert "a mechanism with no one net rate (two reactions, say) is one statement for each" in said
    signed = _record([_conv("lin")],
                     _rate("k*(1 + a*subj)", "k", "a", stmt_type="PopulationTransition",
                           based_on="mass_action") | {"policy": "lin"})
    earlier = json.loads(json.dumps(signed))
    earlier["rows"][-1]["emission"]["derived"] = {"activated_by_0": "modulated_by"}
    assert regulator_warning(signed, earlier) == (
        "`conv`: its rate shows `activated by C` again, as the paths through `x0` give it.")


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
    through each step's coefficient, on J over the coefficients (King and Altman's form): A up, I
    down."""
    factor = ("*(1 + a*amount(subj_0)/(Ha + amount(subj_0)))"
              "/(1 + r*amount(subj_1)/(Hi + amount(subj_1)))")
    *_, emission = _build([_phospho(("activated", "A"), ("inhibited", "I"))], _scheme(
        "Phosphorylation", _at(_TWO_STEPS.format(kf="kf", kr="kr", kc="kc" + factor), 2),
        "kf", "kr", "kc", "a", "r", "Ha", "Hi"))
    assert emission.derived == {}


@pytest.mark.parametrize("rows, twin, scheme", [
    (("x0: X activates A", "c: A + E -> B + E"), "E",
     "obj_from_0_1() + obj_from_1_1() >> obj_to_0_1() + obj_to_1_1() @ k*amount(subj_0)"),
    (("x0: X activates R", "c: L + R -> L + R{pS10}"), "L",
     "obj_from_0_1() + obj_from_1_1() >> obj_to_0_1() + obj_to_1_1() @ k*amount(subj_0)"),
    (("a: E{pS1} + A -> E{pS1} + B", "b: B -> C by K"), r"E\{pS1\}",
     "subj_1() + obj_from_1_0() >> subj_1() + obj_to_0_1() @ k*amount(obj_from_0_0)"),
])
def test_a_catalyst_written_on_both_sides_is_refused_in_a_scheme_as_in_a_rate(rows, twin, scheme):
    """review of #128, then round thirty-one R4: a molecule a chain's conversion takes and gives
    back alike is its catalyst, which a rate refuses but a scheme built, reading it (`E{pS1} + A ->
    E{pS1} + B`) or folding it away, its seed then refused in turn. Refused alike, `by` advised."""
    with pytest.raises(MechanismError, match=rf"takes and gives back `{twin}` alike, its catalyst"):
        built, definitions = _folded(rows, scheme, "joint")
        _build(built, *definitions)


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
#: M: M activating TF, or phosphorylating it and dephosphorylating it again, both ways.
_TURNED = {
    "activated_by": (_regulated("g: TF increases G", "written", "TF", ("activated", "M")),
                     {"tf": "subj_1", "g": "obj_1", "m": "subj_0"}),
    "modulated_by": ((("a: M phosphorylates TF at S1", "b: M dephosphorylates TF at S1",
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


_D_FORMS = ("x: D{-pS5} activates K", "y: D{pS5} inhibits K", "p: K phosphorylates S at S1")


@pytest.mark.parametrize("rows, law, how", [
    (_D_FORMS, "k*(1+subj_1/K)/(1+subj_0/K)", r"activated by D\{-pS5\}`.*never rises as D\{-pS5\} rises.*so it "
                                    r"rises as the input rises \(`k\*subj_0/"),
    (_D_FORMS, "k*subj_0*(1+subj_1/K)", r"inhibited by D\{pS5\}`.*never falls as D\{pS5\} rises.*so it falls "
                              r"as the input rises \(`k/\(1 \+ subj_1/K\)`, in a scheme "
                              r"`amount\(subj_1\)`"),
    (("u: U is a GAP for E", "p: E{gtpbound:on} phosphorylates S at S1"), "k*(1+gap_0/K)",
     r"inhibited by U`.*`k/\(1 \+ gap/K\)`, in a scheme `amount\(gap\)`"),
])
def test_a_reversed_chain_is_told_which_way_its_rate_must_move(rows, law, how):
    """Of two inputs of one molecule, the one reversed is named, by its form and its role."""
    from petab_mcp.operations import refuse_reversed_chains

    rows, definitions = _folded(rows, law, apart=[
        ("j: J phosphorylates D at S5", "indra_default"), ("g: G is a GEF for E", "indra_default")])
    with pytest.raises(MechanismError, match=how):
        refuse_reversed_chains(_record(rows, *definitions))


# ------------------------------------------------------------------- chains: third fuzz round
def _rate_of(stmt_type: str, rate: str, *parameters: str, **more) -> dict:
    return {"statement_type": stmt_type, "policy": "fold", "rate": rate,
            "parameters": list(parameters), **more}


def _folded(rows: tuple[str, ...], law: str, policy: str = "fold", apart=()) -> tuple:
    """``rows`` joined under ``law``, a rate or (``policy="joint"``) a scheme reading `k`, `K`, `kon`
    and `koff`, beside the rows ``apart``: what :func:`_build` takes."""
    last = _row(rows[-1])["statement"]
    ids = [p for p in ("k", "K", "kon", "koff") if re.search(rf"\b{p}\b", law)]
    base = ("mass_action" if last["type"] in ("Conversion", "PopulationTransition")
            else "basal" if last.get("enz", last) is None else "indra_default")
    return [(rows, policy), *apart], [
        _scheme(last["type"], law, *ids, policy=policy) if policy == "joint"
        else _rate_of(last["type"], law, *ids, based_on=base)]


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
        # The catalyst of both steps stands once on each side.
        (["r1: A -> S by E", "r2: S -> P by E"], "E() + A() >> E() + P()"),
        # A step making the molecule new, or turning it, in a state the last row keeps.
        (["r1: C -> D{pS2}", "r2: K phosphorylates D at S1"], "K() + C() >> K() + D(S2='p', S1='p')"),
        (["r1: M -> M{pS5}", "r2: J phosphorylates M{pS5} at S1"],
         "J() + M(S1='u') >> J() + M(S5='p', S1='p')"),
        # Round thirty. A second source of a molecule made in a state: made so.
        (["r1: T increases S{pT2}", "r2: K increases S{pT2}"],
         "K() + T() >> K() + S(T2='p') + T()"),
        (["r1: T increases S{activity:on}", "r2: K increases S{activity:on}"],
         "K() + T() >> K() + S(activity='active') + T()"),
        (["r1: T increases S{pT2}", "r2: X becomes S{pT2}"], "X() + T() >> S(T2='p') + T()"),
        # A source whose product a control row turns on before the last takes it.
        (["r1: Q becomes S", "r2: P activates S", "r3: S{activity:on} becomes L"],
         "Q() + P() >> L() + P()"),
        # A molecule made again is another than the one a step turned: in its start state.
        (["r1: EI phosphorylates HPR at H15", "r2: HPR{pH15} + GLC -> C", "r3: C -> HPR + G6P"],
         "HPR(H15='u') + GLC() + EI() >> HPR(H15='u') + G6P() + EI()"),
        (["r1: S moves from cytoplasm to nucleus", "r2: S{@nucleus} -> W", "r3: W -> S + P"],
         "S(loc='cytoplasm') >> S(loc='cytoplasm') + P()"),
        # Round thirty-one. An enzyme taken and given back by two steps, in the state they write;
        # one also the last row's catalyst, its first step composed all the same.
        (["r1: E{pS1} + S -> ES", "r2: ES -> E{pS1} + P", "r3: P -> R"],
         "E(S1='p') + S() >> R() + E(S1='p')"),
        (["r1: E + S -> ES", "r2: ES -> E + P", "r3: P -> Q by F"],
         "F() + E() + S() >> F() + Q() + E()"),
    ],
)
def test_a_composite_keeps_what_its_steps_take_and_make(rows, rule):
    types = JOIN.join(_row(r)["statement"]["type"] for r in rows)
    base = {"based_on": "mass_action"} if types.endswith(
        ("Conversion", "PopulationTransition", "IncreaseAmount")) else {}
    library = _library([_rate_of(types, "k", "k", **base)])
    parsed = bound_rows(rows, {JOIN.join(_row(r)["prefix"] for r in rows): "fold"}, library)
    stmts = stmts_from_json([with_defaults(r["statement"]) for r in parsed])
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
     "k*enz_1/(1+enz_0/K)", "S(S1=('u', WILD)) >> None",
     {"inhibited_by": ["K"], "activated_by": ["P"]}),
])
def test_a_row_feeding_the_reaction_nothing_it_takes_is_no_step_of_it(rows, law, rule, kinds):
    _, (definition,) = _folded(tuple(rows), law)
    types = JOIN.join(_row(r)["statement"]["type"] for r in rows)
    library = _library([definition | {"statement_type": types}])
    parsed = bound_rows(rows, {"a+b+c": "fold"}, library)
    stmts = stmts_from_json([with_defaults(r["statement"]) for r in parsed])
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
            {"type": "Phosphorylation", "enz": {"name": "A"}, "sub": {"name": "S"},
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


def test_a_rate_reading_what_a_chain_composes_away_is_refused_though_seeded():
    """S, made by C -> S and moved to the nucleus in one step, starts nowhere: the rate reading it
    reads the composite's own product, absent until it runs."""
    with pytest.raises(MechanismError, match=r"its rate reads S, which its steps compose away"):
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
    with pytest.raises(MechanismError, match=r"never fire"):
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
    step = "enz() + sub(mod='off') >> enz() + sub(mod='on') @ k1"
    rows = [(("a: RAF phosphorylates MEK at S218", "p: MEK phosphorylates ERK at T185"), "fold"),
            ("s: X phosphorylates MEK at S222", "two")]
    rate = _rate_of("Phosphorylation", "k*enz_0", "k")
    _build(rows, rate, _scheme("Phosphorylation", step, "k1", policy="two"))
    with pytest.raises(MechanismError, match=r"folds `MEK\{pS218\}` away .* but row 's' makes or "
                                             r"acts on it"):
        _build(rows, rate, _scheme("Phosphorylation", step + "\nsub(S218='u') >> sub(S218='p') @ kx",
                                   "k1", "kx", policy="two"))


# ------------------------------------------------------------------- chains: eighth review round


_EGFR_ON = ("y: L activates EGFR", "indra_default")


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
    *_, end = _build([("r1: K is produced", "indra_default"),
                      (("r2: K inhibits E", "r3: E decreases L"), "joint")],
                     _joint_scheme("DecreaseAmount", "subj_1() + obj_1() >> subj_1() @ "
                                   "k2*amount(subj_0)", "k2"))
    assert end.derived == {"inhibited_by_0": "activated_by"}


def test_a_chain_reaction_is_signed_again_on_a_versions_bounds():
    """A reading of a chain's reactions (`read_coefficients`) is kept and signed again on each
    version's bounds, as J is: `k*exp(-a*S)` falls with the S inhibiting E while `a` is positive,
    and a bound making it negative is refused at the commit."""
    from petab_mcp.operations import refuse_reversed_chains

    record = _record([(("x: S inhibits E", "r: E phosphorylates S at Y1"), "fold")],
                     _rate_of("Phosphorylation", "k*exp(-a*sub)", "k", "a"))
    refuse_reversed_chains(regulation.resign(record, _Problem([_parameter("x_r_a", 1e-3, 1.0)]))[0])
    signed, failed, _ = regulation.resign(record, _Problem([_parameter("x_r_a", -1.0, -0.01)]))
    assert failed == []
    with pytest.raises(MechanismError, match=r"by row 'x', S lowers the reaction of row 'r', but "
                                             r"its net rate rises as S rises"):
        refuse_reversed_chains(signed)


def test_a_chain_reaction_is_refused_on_the_versions_bounds_alone():
    """Round twenty-nine: `k*exp(-a*A)` rises with the A activating E where the bounds make `a`
    negative; refused while building, with every name positive, it could not be written. One that
    can go negative there is said so."""
    from petab_mcp.operations import refuse_reversed_chains, regulator_warning

    rows = [(("x: A activates E", "r: A -> B by E"), "fold")]
    record = _record(rows, _rate_of("Conversion", "k*exp(-a*subj_0)", "k", "a"))
    for low, high, refused in ((-1.0, -0.1, False), (0.1, 1.0, True)):
        signed = regulation.resign(record, _Problem([_parameter("x_r_a", low, high)]))[0]
        assert regulator_warning(signed, None) is None
        with pytest.raises(MechanismError, match="falls as A rises") if refused else nullcontext():
            refuse_reversed_chains(signed)
    rows = [(("x: A inhibits E", "r: A -> B by E"), "fold")]
    record = _record(rows, _rate_of("Conversion", "k*(1-subj_0/K)", "k", "K"))
    signed = regulation.resign(record, _Problem([_parameter("x_r_K", 0.1, 1.0)]))[0]
    assert "its net rate can go negative, or pass a pole" in regulator_warning(
        signed, None)


def test_a_chain_on_a_seeded_complex_is_signed():
    """Round twenty-nine: with `K{!X}` seeded and no rule binding it, the binding's own model left
    the complex out, so its rules made no reaction and D was signed on nothing."""
    complex_ = Agent("K", bound_conditions=[BoundCondition(Agent("X"))])
    rows = [_row(r)["statement"] for r in ("x: D inhibits S", "p: K{!X} phosphorylates S at S1")]
    for rate, derived in (("k/(1+subj_0)", {}), ("k*subj_0", {"inhibited_by_0": "activated_by"})):
        end = _end(_chain(rows, rate, seeds=[
            ("KX", complex_, 1.0), ("S", Agent("S"), 1.0), ("D", Agent("D"), 1.0)]))
        assert (_kinds(end), end.derived) == ({"inhibited_by": ["D"]}, derived)


def test_a_chain_reaction_whose_sign_cannot_be_shown_is_said():
    from petab_mcp.operations import regulator_warning

    record = _record([(("x: S inhibits E", "r: E phosphorylates S at Y1"), "fold")],
                     _rate_of("Phosphorylation", "k*sub/(K + sub^2)", "k", "K"))
    signed, _, _ = regulation.resign(record, _Problem([_parameter("x_r_K", 1e-3, 1e3)]))
    assert "its net rate cannot be shown to move one way as S rises" in (
        regulator_warning(signed, None))


def _substrate_scheme(on="kon", off="koff", cat="k", enzymes=1) -> str:
    """K taking S into a complex and phosphorylating it there, ``enzymes`` K meeting one S, each
    step at its rate, with S read as ``S``."""
    free = " + ".join(["enz_1(sub_1=None)"] * enzymes)
    rest = " + ".join(["enz_1(sub_1=None)"] * (enzymes - 1) + [
        "enz_1(sub_1=1) % sub_1(mod_1='off', enz_1=1)"])
    return (f"{free} + sub_1(mod_1='off', enz_1=None) | {rest} @ {on}, {off}\n"
            "enz_1(sub_1=1) % sub_1(mod_1='off', enz_1=1) >> "
            f"enz_1(sub_1=None) + sub_1(mod_1='on', enz_1=None) @ {cat}"
            ).replace("{S}", "amount(subj_0)")


@pytest.mark.parametrize("steps, way", [
    ({"on": "kon/(1+{S})"}, -1),
    ({"on": "kon*(1+{S})"}, 1),
    ({"off": "koff*(1+{S})"}, -1),
    ({"cat": "k/(1+{S})"}, -1),
    ({"on": "kon/(1+{S})", "cat": "k/(1+{S})"}, -1),
    # Every step stops without S, which the reaction never lacks.
    ({"on": "kon*{S}", "off": "koff*{S}", "cat": "k*{S}"}, 1),
    # Binding sped, turnover slowed: up while K is free, down once S saturates it.
    ({"on": "kon*(1+{S})^2", "cat": "k/(1+{S}/K)"}, None),
    # Two K meeting one S, no one net rate: the step making S{pS1} signs it where none other
    # reads S.
    ({"cat": "k/(1+{S})", "enzymes": 2}, -1),
    ({"on": "kon/(1+{S})", "enzymes": 2}, None),
    ({"on": "kon*(1+{S})", "cat": "k/(1+{S})", "enzymes": 2}, None),
])
def test_what_the_reaction_takes_is_signed_over_all_its_steps(steps, way):
    """S as its rates read it, apart from S as it is taken: read in the binding step alone it was
    read nowhere, and beside the last step's read it went unseen."""
    from petab_mcp.operations import regulator_warning

    scheme = _substrate_scheme(**steps)
    for verb, want in (("inhibits", -1), ("activates", 1)):
        rows, definitions = _folded(
            (f"x: S {verb} K", "p: K phosphorylates S at S1"), scheme, policy="joint")
        if way == -want:
            with pytest.raises(MechanismError, match=r"by row 'x', S .* as S rises"):
                _build(rows, *definitions)
            continue
        record = _record(rows, *definitions)
        (reading,) = record["rows"][-1]["emission"]["rate"]["coefficients"]
        assert reading["way"] == way
        signed, _, _ = regulation.resign(record, _Problem([_parameter("x_p_K", 1e-3, 1e3)]))
        warning = regulator_warning(signed, None) or ""
        assert ("so that is not checked" in warning) == (way is None)
        assert ("it has no one net rate" in warning) == (way is None and "enzymes" in steps)


def test_another_input_is_signed_beside_a_read_of_what_the_reaction_takes():
    """D by the net rate that reads S apart: S's read counts its form bound to K, so it had none."""
    scheme = _substrate_scheme(on="kon/(1+{S})", cat="k/(1+amount(subj_1))").replace(
        "enz_1", "enz_2").replace("sub_1", "sub_2").replace("mod_1", "mod_2")
    rows, definitions = _folded(("x: S inhibits K", "y: D inhibits K",
                                 "p: K phosphorylates S at S1"), scheme, policy="joint")
    end = _end(_build(rows, *definitions))
    assert (_kinds(end), end.derived) == ({"inhibited_by": ["D"]}, {})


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
             r"by row 'x', A lowers the reaction of row 'r', but its net rate rises as A "
             r"rises, beside what mass action does"),
            # The mechanism a chain is based on refusing its last row is named as the binding's.
            ([(("r: RAF phosphorylates MEK at S218", "p: MEK phosphorylates ERK at T185"), "fold")],
             _rate_of("Phosphorylation", "k*enz_0", "k", based_on="basal"),
             r"binding 'r\+p': its mechanism is based on 'basal', which refuses the reaction of row "
             r"'p'.*Base it on an entry"),
        ]],
    # a_joint_scheme_taking_what_its_folded_rows_make_never_fires
    *[(*_joint(rows, scheme, parameters), ModelUpdateError, match) for rows,scheme,parameters,match in [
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
             r"its rate reads B, which its steps compose away"),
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
               "fold")], _PHOS, r"row 'c1' folds into the rate of row 'c3' with nothing carrying "
                                r"its effect: its subject E is the last row's own catalyst"),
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
    # a_chain_is_refused_where_round_seven_found_it_unfaithful
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # A kinase beside what puts its form back: folded, nothing forms what that row takes.
            ([(("p: K phosphorylates A at S1", "c: A{pS1} becomes A{-pS1}"), "fold")],
             _rate_of("PopulationTransition", "k", "k", based_on="mass_action"),
             r"row 'c' needs `A\{pS1\}`, which only row 'p' forms, folded beside it"),
        ]],
    # a_chain_is_refused_where_round_eight_found_it_unfaithful
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # A removal as the last row: what it takes away is its claim.
            ([(("r1: A phosphorylates M at S1", "r2: M{pS1} decreases A"), "fold")],
             _rate_of("DecreaseAmount", "k/obj_1^2", "k"),
             r"by row 'r1', A raises the reaction of row 'r2', but its net rate falls "
             r"as A rises, beside what mass action does"),
            # A subject the reaction takes bound in a complex, as Michaelis and Menten's step does.
            ([(("r1: A inhibits E", "r2: A -> B by E"), "joint")],
             _scheme("Conversion",
                     "subj_1(s=None) + obj_from_0_1(e=None) | subj_1(s=1) % obj_from_0_1(e=1) "
                     "@ kon, koff\nsubj_1(s=1) % obj_from_0_1(e=1) >> subj_1(s=None) + obj_to_0_1() "
                     "@ kc*amount(A())", "kon", "koff", "kc", policy="joint"),
             r"by row 'r1', A lowers the reaction of row 'r2', but its net rate rises "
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
             r"row 'r1' takes A away, which the reaction of row 'r2' has"),
            # The last row's own catalyst carries no row folded before it.
            ([(("x: E inhibits A", "r: E phosphorylates A at T1"), "joint")], _joint_scheme(
                "Phosphorylation", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ "
                "k*amount(subj_0)", "k"),
             r"row 'x' acts as `E`, which the chain reads as the catalyst of row 'r'"),
        ]],
    # a_folded_row_with_no_effect_of_its_own_is_refused
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # A row on the last row's own catalyst, read as that catalyst, carries nothing.
            ([(("r1: E activates E", "r2: E phosphorylates A at T1"), "fold")],
             _rate_of("Phosphorylation", "k*subj_0", "k"),
             r"its subject E is the last row's own catalyst"),
        ]],
    # round twenty-three: the complex a binding makes, fed back to its own formation.
    ([(("x: E{!S} inhibits E", "b: E binds S"), "fold")],
     [_rate_of("Complex", "kf*(1+subj_0)", "kf", based_on="assembly")], MechanismError,
     r"E\{!S\}, which row 'b' makes, drives its reaction"),
    # round eighteen: a folded input read only in a product-first line's undo half reads nowhere.
    ([(("x: S inhibits K", "p: K phosphorylates S at S1"), "joint")], [_joint_scheme(
        "Phosphorylation", "enz_1() + sub_1(mod_1='on') | enz_1() + sub_1(mod_1='off') @ "
        "kq/(1+amount(subj_0)), kc", "kq", "kc")], MechanismError,
     r"its rules read S only where the net rate"),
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
    ([(("a: K phosphorylates S at Y1", "b: S{pY1} phosphorylates T at Y2",
        "c: S phosphorylates T at Y2"), "fold")], [_rate_of("Phosphorylation", "k*enz_0", "k")],
     MechanismError, r"rows 'b' and 'c' are one statement once the other rows turn"),
    # round twenty-four: a row the library builds no rule for, by its own name.
    ([(("a: K phosphorylates A at S1", "b: A{pS1} moves from cytoplasm"), "fold"),
      ("c: A becomes B", "mass_action")], [_rate_of("Phosphorylation+Translocation", "k", "k")],
     MechanismError, r"row 'b', a Translocation, builds no rule under the library's own entries"),
    ([(("u: nothing -> Y by Z", "p: Y phosphorylates S at S1"), "fold")],
     [_rate_of("Phosphorylation", "k*subj_0", "k")], MechanismError,
     r"row 'u', a Conversion, builds no rule .*statement they build \(`Z increases Y`\)"),
    # round twenty-four: steps going round a loop compose to nothing.
    *[([(rows, "fold")], [_rate_of(kind, "k", "k", based_on="mass_action")], MechanismError,
       r"rows 'a' and 'b' are each other's way back")
      for rows, kind in [
        (("a: A becomes Y", "b: Y becomes A", "c: A becomes B"), "PopulationTransition"),
        (("a: A -> Y by E", "b: Y -> A by F", "c: A becomes B"),
         "Conversion+Conversion+PopulationTransition")]],
    # round twenty-four: a step converting the last row's catalyst into its substrate.
    ([(("a: A becomes B", "b: A phosphorylates B at S1"), "fold")],
     [_rate_of("Phosphorylation", "k", "k")], MechanismError,
     r"compose into a reaction taking A, the catalyst of row 'b', one molecule in two roles"),
    # round twenty-four: a catalyst written on both sides, last or folded.
    *[([(rows, "fold")], [_rate_of(kind, "k", "k", based_on="mass_action")], MechanismError,
       rf"row '{row}' takes and gives back `E\{{pS1\}}` alike, its catalyst: write it as one "
       r"\(`\.\.\. by E\{pS1\}`\)") for rows, kind, row in [
        (("a: K phosphorylates E at S1", "b: E{pS1} + S -> E{pS1} + P"),
         "Phosphorylation+Conversion", "b"),
        (("a: A + E{pS1} -> S + E{pS1}", "b: S -> P by E"), "Conversion", "a")]],
    # round twenty-four: a scheme writing its row's catalyst in another state than the row does.
    ([(("x: D inhibits MEK", "p: MEK{pS218} phosphorylates ERK at T185"), "joint"),
      ("q: Q phosphorylates MEK at S218", "indra_default")], [_joint_scheme(
        "Inhibition+Phosphorylation", "enz_1(S218='u') + sub_1(mod_1='off') >> enz_1(S218='u') + "
        "sub_1(mod_1='on') @ kc/(1+amount(subj_0))", "kc")], MechanismError,
     r"`enz_1` writes S218 'u', but its row writes MEK with S218 'p'"),
    # round twenty-four: a member of a binding with no path of its own, read or not.
    *[([(("b: X binds K binds Y", "p: K{~X} phosphorylates S at S1"), "fold")],
       [_rate_of("Phosphorylation", rate, "k")], MechanismError,
       r"row 'b' binds Y, but no path leads from its binding to what row 'p' makes")
      for rate in ("k*members_0_0", "k*members_2_0")],
    # round twenty-four: advice that works: apart, no scheme composing a binding.
    ([(("c: PIP2 -> DAG + IP3 by PLCG", "b: IP3 binds IP3R"), "fold")],
     [_rate_of("Complex", "k*subj_0", "k")], MechanismError,
     r"which a rate composes no binding into: bind the rows apart$"),
    # round twenty-five: a folded step taking a form nothing forms or seeds would never fire.
    *[([((step, last), "fold")], [_rate_of("Phosphorylation", rate, "k")], MechanismError,
       rf"row '{step[0]}' needs `{need}`, which no row that fires forms and nothing seeds")
      for step, last, rate, need in [
        ("k: K phosphorylates M{pS5} at S1", "p: M{pS1} phosphorylates E at S1", "k*enz_0*enz_1",
         r"M\{pS5\}"),
        ("t: M moves from nucleus to cytoplasm", "p: M{@cytoplasm} phosphorylates E at S1",
         "k*agent_0", r"M\{@nucleus\}")]],
    # round twenty-five: a bare role two joined rows fill apart, named by position.
    ([(("r: RAF phosphorylates MEK at S218", "p: MEK{pS218} phosphorylates ERK at T185"), "fold")],
     [_rate_of("Phosphorylation", "k/(1+sub)", "k")], MechanismError,
     r"`sub` is ERK and MEK in the joined statements: write it by its statement's position, "
     r"`sub_0`, `sub_1`"),
    # round twenty-five: two rows INDRA builds one rule for, named, in either order.
    *[([(rows + ("t: X{@nucleus} increases G",), "fold")],
       [_rate_of("IncreaseAmount", "k*agent_0", "k")], MechanismError,
       r"rows '[mn]' and '[mn]' build two INDRA rules of one name")
      for rows in [("m: X{pS1} moves from cytoplasm to nucleus",
                    "n: X{-pS1} moves from cytoplasm to nucleus"),
                   ("n: X{-pS1} moves from cytoplasm to nucleus",
                    "m: X{pS1} moves from cytoplasm to nucleus")]],
    # round twenty-six: a need is a form, by its value and bonds: a row turning it away, or another
    # site, forms none.
    *[([(rows, "fold")], [_rate_of("Phosphorylation", rate, "k")], MechanismError,
       rf"row '{row}' needs `{need}`, which no row that fires forms and nothing seeds")
      for rows, rate, row, need in [
        (("x: X inhibits M as kinase", "k: K phosphorylates M{kinase:on} at S1",
          "p: M{pS1} phosphorylates E at S1"), "k*enz_1/(1+subj_0)", "k", r"M\{kinase:on\}"),
        (("u: M moves from nucleus to membrane", "t: M moves from nucleus to cytoplasm",
          "p: M{@cytoplasm} phosphorylates E at S1"), "k*agent_1", "[ut]", r"M\{@nucleus\}"),
        (("k: K phosphorylates M{!X} at S1", "p: M{pS1} phosphorylates A at S1"), "k*enz_0", "k",
         r"M\{!X\}"),
        (("k: K phosphorylates M at S1", "p: P dephosphorylates M{pS5} at S1",
          "r: M{pS1} phosphorylates E at S2"), "k*enz_0/(1+enz_1)", "p", r"M\{pS5\}")]],
    # round twenty-six: a feedback row acting as the form the last row's catalyst folds from.
    *[([(rows, "fold")], [_rate_of("Phosphorylation", rate, "k")], MechanismError,
       r"row 'b' acts as `M\{pS1\}`, which the chain reads as the catalyst of row 'r'")
      for rows, rate in [
        (("a: K phosphorylates M at S1", "b: M{pS1} inhibits K", "r: M{pS1} phosphorylates E at S2"),
         "k*enz_0*(1+subj_1)"),
        (("a: K{-pS9} phosphorylates M at S1", "b: M{pS1} phosphorylates K at S9",
          "r: M{pS1} phosphorylates E at S2"), "k*enz_0"),
        (("b: M{pS1} phosphorylates K at S9", "a: K{-pS9} phosphorylates M at S1",
          "r: M{pS1} phosphorylates E at S2"), "k*enz_1")]],
    # round twenty-six: the last row's catalyst in a form no folded row forms, read by another
    # row's agent of its name; an activator's object form kept.
    ([(("a: X activates M", "z: M{pS1} increases G"), "fold")],
     [_rate_of("IncreaseAmount", "k*subj_0*obj_0", "k")], MechanismError,
     r"row 'z' asks for `M\{pS1\}`, which folding `a` takes out"),
    ([(("x: X activates K{pS5}", "r: K{activity:on} phosphorylates S at S1"), "fold"),
      ("l: L phosphorylates K at S5", "indra_default")],
     [_rate_of("Phosphorylation", "k*subj_0", "k")], MechanismError,
     r"row 'r' asks for `K\{pS5\}`, which folding `x` takes out"),
    # round twenty-six: bound to a member as written, though free of another.
    ([(("b: IKB binds NFKB binds P", "m: NFKB{~IKB, !P} moves from cytoplasm to nucleus"), "fold")],
     [_rate_of("Translocation", "k*members_2_0/(1+members_0_0)", "k")], MechanismError,
     r"row 'b' binds `NFKB`, which the chain's last row takes"),
    # round twenty-six: a second source of the last row's product its scheme reads nowhere, or a
    # rate where it is no subject to enter the reaction.
    *[([((row, "p: K phosphorylates S at S1"), policy)], [definition], MechanismError, match)
      for row, policy, definition, match in [
          (row, "joint", _scheme("Phosphorylation", "enz_1() + sub_1(mod_1='off') >> enz_1() + "
                                                    "sub_1(mod_1='on') @ kc", "kc", policy="joint"),
           rf"row '{row[0]}' is folded into the reaction of the row joined last, {what}, but the "
           rf"scheme reads {name} nowhere")
          for row, what, name in [("c: U increases S{pS1}", "its subject U an input of it", "U"),
                                  ("j: J phosphorylates S at S1", "its subject J an input of it", "J")]
      ]],
    # round twenty-six: a complex's members alike in either order, each read.
    *[([(("b: A binds B binds C", "p: A{!B, !C} phosphorylates S at S1"), "fold"), (w, "indra_default")],
       [_rate_of("Phosphorylation", "k*members_1_0", "k")], MechanismError,
       r"C, an input of it, is read nowhere: read it by its role \(`members_2_0`\)")
      for w in ("w: B binds C", "w: C binds B")],
    # round twenty-seven: a move of the last row's catalyst in the form it starts in; a need
    # written as the object's other activity, or carried by the rows that need it; rows feeding
    # each other's catalysts, which nothing starts.
    ([(("m: M moves from cytoplasm to nucleus", "r: M{@cytoplasm} phosphorylates E at S1"),
       "fold")], [_rate_of("Phosphorylation", "k/(1+agent_0)", "k")], MechanismError,
     r"row 'm' folds into the rate of row 'r' with nothing carrying its effect"),
    ([(("x: X inhibits M{kinase:on}", "p: M phosphorylates E at S1"), "fold")],
     [_rate_of("Phosphorylation", "k*enz_1/(1+subj_0/K)", "k", "K")], MechanismError,
     r"row 'x' needs `M\{kinase:on\}`, which no row that fires forms"),
    ([(("k: K phosphorylates M{!X} at S1", "c: M{!X} moves from cytoplasm to nucleus",
        "p: M{pS1, @nucleus} phosphorylates A at S1"), "fold")],
     [_rate_of("Phosphorylation", "k*enz_0*enz_2", "k")], MechanismError,
     r"needs `M\{!X\}`, which no row that fires forms"),
    ([(("b: Y{pS1} phosphorylates X at S1", "a: X{pS1} phosphorylates Y at S1",
        "c: Y{pS1} phosphorylates Z at S1", "p: Z{pS1} phosphorylates T at S1"), "fold")],
     [_rate_of("Phosphorylation", "k*enz_2", "k")], MechanismError,
     r"row 'b' needs `Y\{pS1\}`, which only 'a' form, each waiting on what the others form"),
    # round twenty-seven: one molecule in two roles under a joint scheme too.
    ([(("a: K phosphorylates M at S1", "b: M{pS1} inhibits K", "r: M{pS1} phosphorylates E at S2"),
       "joint")], [_scheme("Phosphorylation", "sub_2(mod_2='off') >> sub_2(mod_2='on') @ "
                                              "kc*amount(enz_0)", "kc", policy="joint")],
     MechanismError, r"row 'b' acts as `M\{pS1\}`"),
    # round twenty-seven: a control row acting on the last row's product, or a step putting back
    # another's site only on the product, drives nothing.
    *[([(rows, "fold")], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)], **more)],
        MechanismError, rf"no path leads from \['{loose}'\]")
      for rows, stype, rate, more, loose in [
        (("x: X activates S{pS1}", "p: K phosphorylates S at S1"), "Phosphorylation",
         "k*enz_1*subj_0", {}, "x"),
        (("x: X activates C", "p: A -> C"), "Conversion", "k/(1+subj_0/K)", {}, "x"),
        (("j: J phosphorylates S at S2", "d: P dephosphorylates S{pS1} at S2",
          "p: K phosphorylates S at S1"), "Phosphorylation", "k*enz_2*enz_0/(1+enz_1/K)", {}, "d"),
        (("x: X activates G", "s: T increases G"), "IncreaseAmount", "k/(1+subj_0/K)", {}, "x"),
        (("r0: U inhibits M", "r1: Q -> M by X"), "Conversion", "k*subj_1*subj_0",
         {"based_on": "mass_action"}, "r0")]],
    # round twenty-eight: a move of the last row's catalyst its rate does not read; a cause a row
    # names bare, though another row names it in a form a third makes; a folded catalyst in a
    # state nothing forms; a degradation, acting only by its target's loss; a composite reading its
    # own product; a second source a scheme reads nowhere; a catalyst folded out unread that
    # another binding takes.
    *[([(rows, "fold")], [_rate_of("Phosphorylation", rate, "k")], MechanismError, match)
      for rows, rate, match in [
        (("m: M moves from cytoplasm to nucleus", "r: M{@nucleus} phosphorylates E at S1"), "k",
         r"row 'm' folds into the rate of row 'r' with nothing carrying its effect: M, an input of "
         r"it, is read nowhere"),
        (("b: X binds K", "p: K{!X} phosphorylates M at S1", "q: K phosphorylates M at S5",
          "r: M{pS1, pS5} phosphorylates A at S2"), "k*members_0_0",
         r"row 'q' folds into the rate of row 'r' with nothing carrying its effect: K, an input of "
         r"it, is read nowhere"),
        (("k: K phosphorylates X at S5", "q: X{pS5, pS1} phosphorylates M at S1",
          "p: M{pS1} phosphorylates A at S1"), "k*enz_0",
         r"row 'q' needs `X\{pS1\}`, which no row that fires forms"),
        (("c: M -> N", "d: M is degraded", "r: N phosphorylates A at S1"), "k/(1+obj_from_0_0)",
         r"row 'd' folds into the rate of row 'r' with nothing carrying its effect: it has no "
         r"subject, no row drives it, and it converts nothing"),
        (("a: A -> S", "p: K phosphorylates S at S1"), "k*sub_1",
         r"its rate reads S, which its steps compose away: the reaction makes S and takes A"),
        *[(("q: P dephosphorylates S at S1", drain, "p: K phosphorylates S at S1"), "k/(1+enz_0)",
           rf"row '{drain[0]}' takes S\{{-pS1\}} away, which the reaction of row 'p' has")
          for drain in ("d: S{-pS1} is degraded", "c: S{-pS1} -> W")],
        (("b: S binds S", "r: K phosphorylates S{~S} at S1"), "k*members_0_0",
         r"by row 'b', S lowers the reaction of row 'r', but its net rate rises as S "
         r"rises"),
    ]],
    ([(("d: IKB is degraded", "b: IKB binds NFKB", "m: NFKB{~IKB} moves from cytoplasm to nucleus"),
       "fold")], [_rate_of("Translocation", "k/(1+members_0_1/K)", "k", "K")], MechanismError,
     r"row 'd' folds into the rate of row 'm' with nothing carrying its effect: it has no subject"),
    ([(("j: J phosphorylates S at S1", "p: K phosphorylates S at S1"), "joint")],
     [_scheme("Phosphorylation", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ kc",
              "kc", policy="joint")], MechanismError, r"the scheme reads J nowhere"),
    *[([(("r: RAF phosphorylates MEK at S218", "m: MEK{pS218} phosphorylates ERK at T185"), "fold"),
        (other, "fold2")], [_rate_of("Phosphorylation", "k*enz_0", "k"),
                            _rate_of("Phosphorylation", rate, "k", policy="fold2")], MechanismError,
       rf"binding 'r\+m' folds `MEK` out of its reaction, read nowhere, .* but binding "
       rf"'{other[0][0]}\+q' makes, changes or takes it away")
      for other, rate in [(("y: Y binds MEK", "q: MEK{!Y} phosphorylates Q at S1"), "k*members_0_0"),
                          (("t: T increases MEK", "q: MEK phosphorylates Q at S1"), "k*subj_0")]],
    # round twenty-nine: a folded row taking away what the reaction has or goes through, not as it
    # does.
    (*_folded(("d: X decreases S", "p: S -> P by K"), "k/(1+subj_0)"), MechanismError,
     r"takes S away"),
    (*_folded(("d: X decreases S", "p: S -> P by K"),
     "subj_1() + obj_from_0_1() >> subj_1() + obj_to_0_1() @ k/(1+amount(subj_0))",
     policy="joint"), MechanismError, r"takes S away"),
    (*_folded(("d: S -> P by J", "p: S -> P + Q by K"), "k*(1+subj_0/subj_1)"), MechanismError,
     r"takes S away"),
    (*_folded(("d: X decreases B", "a: A -> B by U", "p: B becomes C"), "k*subj_1/(1+subj_0)"),
     MechanismError, r"takes B away"),
    (*_folded(("d: B -> W by X", "a: A -> B by U", "p: B becomes C"), "k*subj_1/(1+subj_0)"),
     MechanismError, r"takes B away"),
    (*_folded(("b: X binds K", "d: D decreases X{!K}", "p: X{!K} autophosphorylates at Y1"),
     "k*members_1_0/(1+subj/K)"), MechanismError, r"takes"),
    (*_folded(("b: X binds K", "d: D decreases K{!X}", "p: X{!K} autophosphorylates at Y1"),
     "k*members_1_0/(1+subj/K)"), MechanismError, r"takes"),
    (*_folded(("d: X -> Y by D", "i: Y inhibits J", "p: J phosphorylates K{!X} at S1"),
     "k/(1+subj_1*obj_from_0)", apart=[("b: X binds K", "indra_default")]), MechanismError,
     r"takes X away"),
    (*_folded(("d: X decreases M", "p: M phosphorylates E at S1"), "k*enz_1/(1+subj_0)",
     apart=[("t: T increases M", "indra_default")]), MechanismError,
     r"takes? M away|taking M away"),
    # round twenty-nine: an input its rows hand on, or that nothing feeds, read nowhere.
    (*_folded(("m: MDM2 moves from cytoplasm to nucleus", "n: NUTLIN binds MDM2",
     "b: MDM2{@nucleus, ~NUTLIN} binds TP53", "t: TP53{~MDM2} increases CDKN1A"),
     "k*members_0_1/(1+members_1_2/K)"), MechanismError, r"MDM2, an input of it"),
    (*_folded(("m: NFAT moves from cytoplasm to nucleus", "n: YWHA binds NFAT",
     "t: NFAT{@nucleus, ~YWHA} increases IL2"), "k/(1+members_0_1/K)"), MechanismError,
     r"NFAT, an input of it"),
    (*_folded(("a: E + S -> ES", "d: ES -> E + P", "p: P phosphorylates M at S2"), "k"),
     MechanismError, r"an input of it"),
    (*_folded(("x: K phosphorylates S at S1", "a: CYC + S{pS1} -> C",
     "p: C phosphorylates M at S2"), "k*enz_0"), MechanismError, r"CYC, an input of it"),
    (*_folded(("a: A becomes B", "b: B becomes A", "p: B phosphorylates M at S2"), "k"),
     MechanismError, r"rows 'a' and 'b' are each other's way back"),
    # round twenty-nine: a homodimer's molecule, unread or moving the rate against its binding.
    (*_folded(("b: EGFR binds EGFR", "t: EGFR{!EGFR} autophosphorylates at Y1068"), "k"),
     MechanismError, r"EGFR, an input of it"),
    (*_folded(("b: S binds S", "r: K phosphorylates S{~S} at S1"), "k*members_0_0"),
     MechanismError, r"as S rises"),
    # round twenty-nine: a subject the reaction takes in the form the chain strips.
    (*_folded(("k: K phosphorylates S at S5", "x: S{pS5} inhibits J",
     "p: J phosphorylates S at S1"), "k*subj_1/(1+enz_0)"), MechanismError, r"as S rises"),
    # round twenty-nine: a read of what the steps compose away, steps round a loop, one claim
    # written twice.
    (*_folded(("a: A -> S", "p: K phosphorylates S at S1"), "k*sub_1"), MechanismError,
     r"compose away"),
    (*_folded(("a: S{~X} moves from cytoplasm to nucleus", "b: X binds S",
     "c: K phosphorylates S{@cytoplasm} at S1"), "k*members_0_1"), MechanismError,
     r"a rate composes no binding"),
    (*_folded(("b: S increases P", "a: P -> S", "d: S becomes K"), "k"), MechanismError,
     r"go round a loop"),
    (*_folded(("a: A -> B", "b: A becomes B"), "k*obj_from_0"), MechanismError,
     r"are one statement"),
    # round twenty-nine: a drain under a joint scheme.
    (*_folded(("q: P dephosphorylates S at S1", "d: S{-pS1} is degraded",
     "p: K phosphorylates S at S1"),
     "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') @ k/(1+amount(enz_0))",
     policy="joint"), MechanismError, r"takes S\{-pS1\} away"),
    # An input cancelled out of a scheme with no one net rate (two K meeting S), read nowhere.
    (*_folded(("x: X activates K", "p: K phosphorylates S at S1"),
     "enz_1(sub_1=None) + enz_1(sub_1=None) + sub_1(mod_1='off', enz_1=None) | "
     "enz_1(sub_1=None) + enz_1(sub_1=1) % sub_1(mod_1='off', enz_1=1) @ kon, koff\n"
     "enz_1(sub_1=1) % sub_1(mod_1='off', enz_1=1) >> enz_1(sub_1=None) + "
     "sub_1(mod_1='on', enz_1=None) @ k*(amount(subj_0)+1)/(amount(subj_0)+1)", policy="joint"),
     MechanismError, "the scheme reads X nowhere"),
    # P{pS1} acts bound to the other P, which is the input: the binding turns neither's state.
    (*_folded(("b: P{pS1} binds P", "p: P{pS1, !P} phosphorylates S at S2"), "k*enz"),
     MechanismError, r"`members_1_0`"),
    # M, read, its removal folded away, and made by a row outside: it would only build up.
    (*_folded(("d: X decreases M", "p: M phosphorylates E at S1"), "k*enz_1/(1+subj_0)",
     apart=[("t: T increases M", "indra_default")]), MechanismError, "row 't' makes it: it would"),
    # FOXO{pS1}, which no rule makes once AKT's row is folded, made by another row: in a scheme too.
    *[(*_folded(("x: AKT phosphorylates FOXO at S1", "p: FOXO{-pS1} phosphorylates S at S2"), law,
       policy=policy, apart=[("o: J phosphorylates FOXO at S1", "indra_default")]),
       MechanismError, r"folds `FOXO\{pS1\}` away")
      for policy, law in (("fold", "k/(1+enz_0)"), (
          "joint", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') "
          "@ k/(1+amount(enz_0))"))],
    # round thirty: an input of a step, read nowhere, a control row acting on it or not.
    *[(*_folded(rows, law, policy=policy), MechanismError, match) for rows, law, policy, match in [
        (("a: A20 inhibits IKK", "p: IKK phosphorylates IKB at S32", "d: IKB{pS32} is degraded"),
         "k/(1+subj_0/K)", "fold", "IKK, an input of it"),
        (("a: A20 inhibits IKK", "p: IKK phosphorylates IKB at S32", "d: IKB{pS32} is degraded"),
         "sub(mod_1='off') >> None @ k/(1+amount(subj_0)/K)", "joint", "the scheme reads IKK nowhere"),
        (("a: E + S -> ES", "d: ES -> E + P", "p: P phosphorylates M at S2"), "k*obj_from_1_0",
         "fold", "E, an input of it"),
        (("a: E + S -> ES", "d: ES -> E + S{pS1}", "p: S{pS1} phosphorylates M at S2"), "k",
         "fold", "an input of it"),
        # A step driven by what the steps make and use up.
        *[((*rows, last), "k", "fold", "go round a loop") for rows, last in [
            (("y: S activates E", "a: P -> S by E{activity:on}"), "d: S becomes K"),
            (("y: S phosphorylates E at S1", "a: P -> S by E{pS1}"), "d: S becomes K"),
            (("y: S binds E", "a: P -> S by E{!S}"), "d: S becomes K"),
            (("a: P -> S by S",), "d: S becomes K"),
            (("a: A increases A",), "d: A becomes B"),
            (("a: A increases A",), "d: P phosphorylates A at S1")]],
        (("a: P -> S by S", "d: S becomes K"), "obj_from() >> target() @ k", "joint",
         "go round a loop"),
        # A molecule made twice over, once on its way to itself.
        *[(rows, "k", "fold", "both make `P`") for rows in [
            ("a: Q -> P + S", "b: S -> P", "c: P -> Z"), ("b: S -> P", "a: Q -> P + S", "c: P -> Z"),
            ("a: Q -> P + S", "b: S becomes P", "c: P is degraded")]],
        # What makes the molecule already turned composes under no kinase turning it, in any order.
        *[(rows, "k", "fold", "which it does not make") for a, b, c in [
            ("a: Y phosphorylates X at S5", "b: Z becomes X{pS5}", "c: X{pS5} becomes L"),
            ("a: X moves from cytoplasm to nucleus", "b: T increases X{@nucleus}",
             "c: K phosphorylates X{@nucleus} at S1")] for rows in [(a, b, c), (b, a, c)]],
        *[(rows, "k", "fold", "take twice") for rows in [
            ("a: S + S -> S{pS1}", "b: S moves from cytoplasm to nucleus", "c: S becomes P"),
            ("b: S moves from cytoplasm to nucleus", "a: S + S -> S{pS1}", "c: S becomes P")]],
        (("a: Q increases S", "b: P activates S", "c: S{activity:on} is degraded"), "k", "fold",
         "undo each other"),
        # The one form the last row asks for, which nothing forms.
        (("g: TSC2 is a GAP for RHEB", "r: RHEB{gtpbound:on} activates MTOR"), "k/(1+gap/K)",
         "fold", r"needs `RHEB\{gtpbound:on\}`"),
        (("g: TSC2 is a GAP for RHEB", "r: RHEB{gtpbound:on} activates MTOR"),
         "obj(activity='inactive') >> obj(activity='active') @ k/(1+amount(gap)/K)",
         "joint", r"needs `RHEB\{gtpbound:on\}`"),
        # The reaction's own product read beside the input it is made from: absent, no input.
        (("x: S inhibits K", "p: K phosphorylates S at S1"),
         "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') "
         "@ k*(1+amount(subj_0))/(1+amount(sub_1(mod_1='on')))^3", "joint", "rises as S rises"),
        (("x: A inhibits E", "r: A -> A{pS1} by E"), "k*(1+subj_0)/(1+obj_to_1)^3", "fold",
         "rises as A rises"),
    ]],
    # A conversion making the reaction's product from another substrate, or from a form of its own
    # the reaction does not take, whatever the rate reads.
    *[(*_folded((a, "b: S -> P by K"), law, policy=policy), MechanismError,
       r"row 'a' makes P from A, which the reaction of row 'b' does not take")
      for a in ["a: A -> P by J", "a: A -> P + X by J"] for policy, law in [
        ("fold", "k*(1+subj_0)"), ("fold", "k*(subj_1+subj_0*obj_from_0)"),
        ("joint", "subj_1() + obj_from_1() >> subj_1() + obj_to_1() @ k*(1+amount(subj_0))")]
      if policy == "fold" or "X" not in a],
    (*_folded(("a: A -> P by J", "x: A inhibits K", "b: S -> P by K"), "k*(1+subj_0)/(1+subj_1)"),
     MechanismError, "makes P from A"),
    *[(*_folded(("c: A -> S{pS1}", "p: K phosphorylates S at S1"), law, policy=policy),
       MechanismError, r"row 'c' makes S\{pS1\} from A") for policy, law in [
        ("fold", "k*enz_1"), ("fold", "k*enz_1*(1+obj_from)"),
        ("joint", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ k")]],
    *[(*_folded((f"a: S{{{mine}}} -> P by J", f"b: S{{{own}}} -> P by K"), "k*(1+subj_0)",
                apart=[(apart, "indra_default")]), MechanismError, r"row 'a' takes S\{.*\} away")
      for mine, own, apart in [("pS5", "-pS5", "f: F phosphorylates S at S5"),
                               ("!D", "~D", "f: S binds D")]],
    # A step whose own enzyme is the form the last row makes.
    *[(*_folded((step, "c: L phosphorylates S{pS1} at T5"), "k"), MechanismError,
       r"S\{pT5\}, which row 'c' makes") for step in (
        "a: S{pT5} phosphorylates S at S1", "a: S{-pT5} -> S{pS1, -pT5} by S{pT5}")],
    # Two bindings whose joined prefixes spell one name.
    ([(("a_b: D inhibits K", "c: K phosphorylates S at S1"), "fold"),
      (("a: E inhibits L", "b_c: L phosphorylates T at S1"), "fold")],
     [_rate_of("Phosphorylation", "k/(1+subj/K)", "k", "K")], MechanismError,
     r"binding 'a\+b_c' names a parameter or rule as another row or binding names its own \(a_b_c_"),
    # A step taking the form the last row makes: the reaction takes the form before both.
    (*_folded(("b: S{pT5} -> S{pS1, -pT5} by K", "c: L phosphorylates S{pS1} at T5"), "k"),
     ModelUpdateError, r"nothing forms c: S\(.*T5='p'"),
    # round thirty: what a second source makes or uses up beside the reaction, and what a scheme
    # reads or holds of what a folded row takes away.
    *[(*_folded(rows, law, policy=policy, apart=[(apart, "indra_default")]), MechanismError, match)
      for rows, law, policy, apart, match in [
        (("a: S -> W by J", "p: K decreases S"), "k*(1+subj_0)", "fold",
         "w: W phosphorylates T at S1", "folds `W` away"),
        (("a: S -> W by J", "p: K decreases S"),
         "obj_1() + subj_1() >> subj_1() @ k*(1+amount(subj_0))", "joint",
         "w: W phosphorylates T at S1", "folds `W` away"),
        (("a: T becomes L", "c: L is produced"), "k*source_0", "fold", "q: U increases T",
         "row 'a' makes L from T, which the reaction of row 'c' does not take"),
        (("a: X decreases M", "p: M increases G"),
         "None >> obj_1() @ k*amount(subj_1)/(1+amount(subj_0))", "joint", "t: V increases M",
         "it would only build up"),
        (("a: X decreases M", "p: M increases G"),
         "subj_1() >> subj_1() + obj_1() @ k/(1+amount(subj_0))", "joint", "t: V increases M",
         "it would only build up"),
        (("x: L activates K", "p: K phosphorylates S{!L} at S1"), "k/(1+subj_0)", "fold",
         "b: L binds S", "falls as L rises"),
        *[(("x: D binds RAF", "p: RAF{~D} phosphorylates MEK at S218"), law, policy,
           "v: D binds RAF", r"folds `D\{!RAF\}` away") for policy, law in [
            ("fold", "k/(1+members_0_0/K)"), ("joint", "enz() + sub(mod_1='off') >> "
             "enz() + sub(mod_1='on') @ k/(1+amount(members_0_0)/K)")]],
        (("d: X decreases M", "p: M phosphorylates E at S1"), "k*enz_1/(1+subj_0)", "fold",
         "u: U increases M", "it would only build up"),
      ]],
    # round thirty-one: a read of what a step makes, a step's molecule in both roles, a molecule
    # made where the chain does not place it, the last row's catalyst taken by its steps, a read
    # moving against its row, and an input in the reaction read so it moves nothing.
    *[(*_folded(rows, law, apart=apart), MechanismError, match)
      for rows, law, apart, match in [
        (("c: PIP2 -> PIP3 by PI3K", "x: PIP3 activates PDK1",
          "p: PDK1 phosphorylates AKT at T308"), "k*subj_0*subj_1*enz", [],
         r"reads `activated by PIP3`, which its binding folds away as a step of its reaction"),
        (("a: A moves from cytoplasm to nucleus",
          "b: A{@nucleus} phosphorylates A{@cytoplasm} at S1", "z: D phosphorylates A{pS1} at T2"),
         "k", [],
         r"row 'a' changes A, both the catalyst and what row 'b' takes"),
        (("a: J increases P{@nucleus}", "z: S -> P by K"), "k*(1+subj_0)",
         [("c: P{@cytoplasm} phosphorylates Q at S1", "indra_default")],
         r"row 'z' makes P with its location unwritten, so in the cytoplasm"),
        (("a: E + S -> ES", "b: ES -> E + P", "z: P -> Q by E"), "k", [],
         r"taking E, the catalyst of row 'z', one molecule in two roles"),
        (("a: A1 -> B1", "x: B1 activates E", "p: B1 -> C1 by E"), "k/(1+obj_from_0_0/K)", [],
         r"by row 'a', 'x', A1 raises the reaction of row 'p', but its net rate falls"),
        (("x: S{pS5} inhibits K", "p: K phosphorylates S at S1"),
         "k*enz_1*(subj_0**2 - (subj_0 - 1)*(subj_0 + 1))",
         [("q: Q phosphorylates S at S5", "indra_default")],
         r"S\{pS5\}, an input of it, is in the reaction too"),
      ]],
    # round thirty-one: a molecule named as a parameter its binding mints.
    (*_folded(("x: D inhibits K", "p: K phosphorylates x_p_k at S1"), "k*enz/(1+subj_0)"),
     ModelUpdateError, r"`x_p_k` names two components of the model"),
    # round thirty-two: a composite's catalyst read against its row, mass action and all; a
    # catalyst the composite takes or makes; a step making a catalyst others give back; a fork; a
    # substrate a folded row uses up beside a synthesis; a conversion half written; a scheme of the
    # last row's claim alone over steps making new what it takes; steps going round a loop; what
    # only a row folded beside forms; an input of a scheme said by its form; a scheme making P
    # where the chain does not place it; a scheme reading a form folded away; an input the steps
    # give back; a read of a seed the model computes.
    *[(*_folded(rows, law, policy=policy, apart=apart), MechanismError, match)
      for rows, law, policy, apart, match in [
        (("a: E + S -> ES", "p: ES -> E + B"), "k/(obj_from_0_0*(1+obj_from_0_0/K))", "fold", [],
         r"E raises the reaction of row 'p', but its net rate falls as E rises, mass action and"),
        (("a: S -> M by E{pS1}", "p: M + E -> B"), "k", "fold",
         [("q: Q phosphorylates E at S1", "indra_default")],
         r"a reaction taking E, the catalyst of row 'a', one molecule in two roles"),
        (("a: Y -> B + E", "z: B -> D by E"), "k", "fold", [],
         r"a reaction making E, the catalyst of row 'z', one molecule in two roles"),
        (("a: K phosphorylates E at S1", "b: E{pS1} + S -> ES", "z: ES -> E{pS1} + P"), "k",
         "fold", [], r"row 'a' makes `E\{pS1\}`, which rows 'b', 'z' take and give back alike"),
        (("a: Y -> B + C", "b: C -> A", "z: A + B -> D"), "k", "fold", [],
         r"row 'a' makes `B`, which the chain's last steps take with what else it makes"),
        (("a: A -> P by J", "z: K increases P"), "k", "fold", [],
         r"makes P from A, .* folded, A would not be used up, and nothing in the rate stands"),
        (("a: S{pS1} -> S{pT2}", "z: S{-pS1, pT2} -> P"), "k", "fold",
         [("q: K phosphorylates S at S1", "indra_default")],
         r"row 'a' turns `S\{pS1\}` into `S\{pT2\}`, which leaves unwritten 1 state.*"
         r"`S\{pT2, pS1\}` where they stay as they were"),
        (("a: A{pS1, @nucleus} -> A", "z: A -> P"), "k", "fold",
         [("q: K phosphorylates A at S1", "indra_default")],
         r"`A\{-pS1, @nucleus\}`, made new\)"),
        (("a: E + S -> ES", "d: ES -> E + P"),
         "obj_from_0_1() >> obj_to_0_1() + obj_to_1_1() @ k", "joint", [],
         r"composing with it into one reaction, `E \+ S -> E \+ P`"),
        (("a: E + S -> ES", "r: ES -> E + S", "d: ES -> E + P"), "k", "fold", [],
         r"rows 'a' and 'r' are each other's way back"),
        (("a: E + S -> ES", "r: ES -> E + S", "d: ES -> E + P"),
         "obj_from_0_0() + obj_from_1_0() >> obj_to_0_2() + obj_to_1_2() @ k", "joint", [],
         r"rows 'a' and 'r' are each other's way back"),
        (("a: E + S -> ES", "b: ES -> E + B", "x: E inhibits K", "p: K phosphorylates B at S2"),
         "k*enz_3", "fold", [], r"E, an input of it, is in the reaction too"),
        (("x: S{pS5} inhibits K", "p: K phosphorylates S at S1"),
         "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ k", "joint", [("q: Q phosphorylates S at S5", "indra_default")],
         r"its subject S\{pS5\} an input of it, but the scheme reads S\{pS5\} nowhere"),
        (("a: J increases P{@nucleus}", "z: S -> P by K"),
         "subj_1() + obj_from_0_1() >> subj_1() + obj_to_0_1() @ k*(1+amount(subj_0))", "joint",
         [("c: P{@cytoplasm} phosphorylates Q at S1", "indra_default")],
         r"row 'z' makes P with its location unwritten, so in the cytoplasm"),
        (("a: A -> B by U", "b: T increases B"), "k*(1+subj_0)*(1+obj_from_0)", "fold", [],
         r"row 'a' makes B from A, which the reaction of row 'b' does not take"),
        (("r1: A -> B by U", "r2: B -> C"), "obj_from_0_1() >> obj_to_0_1() @ k*amount(subj_0)",
         "joint", [], r"row 'r1' feeds it as a step, composing with it into one reaction, `A -> C`"),
        (("a: S -> P{@nucleus} by K", "t: P moves to nucleus"), "k", "fold", [],
         r"row 'a' makes P\{@nucleus\} from S, which the reaction of row 't' does not"),
      ]],
    *[(*_folded(rows, law), MechanismError, match) for rows, law, match in [
        (("a: K phosphorylates S at S1", "p: P dephosphorylates S at S1"), "k*enz_1",
         r"row 'p' needs `S\{pS1\}`, which only row 'a' forms, folded beside it"),
    ]],
])
def test_a_chain_is_refused_where_a_fuzz_round_found_it_unfaithful(rows, definitions, error, match):
    with pytest.raises(error, match=match):
        _build(rows, *definitions)


@pytest.mark.parametrize("amount", ["x_p_rate", "x_p_rate*2"])
def test_a_seed_reading_a_rate_is_refused(amount):
    """Round thirty-two: libSBML's circular dependency, the seed reading the rate over its own
    species."""
    rows, definitions = _folded(("x: D inhibits K", "p: K phosphorylates S at S1"),
                                "k*enz/(1+subj_0)")
    with pytest.raises(ModelUpdateError, match=r"seed 'S' starts at .* reads `x_p_rate`"):
        _build(rows, *definitions, seeds=[("S", Agent("S"), amount)])


@pytest.mark.parametrize("row", ["a: A{pS1} becomes A{pT2}", "a: A{pS1} -> A{pT2}"])
def test_a_row_turning_a_molecule_into_itself_half_written_is_refused(row):
    """Round thirty-two: alone, the rule making A{pT2} new without S1 failed in BioNetGen."""
    with pytest.raises(MechanismError, match=r"row 'a' turns `A\{pS1\}` into `A\{pT2\}`"):
        _built([("q: K phosphorylates A at S1", "indra_default"), (row, "mass_action")])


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
            # C read, D left out of the rules.
            (("r1: C increases D", "r2: D decreases A"), "obj_1() >> None @ k1*amount(subj_0)",
             ("k1",)),
            # A binding read by its ligand, as a rate reads it.
            (("c: EGF binds EGFR", "p: EGFR{!EGF} phosphorylates S at Y1"),
             "sub_1(mod_1='off') >> sub_1(mod_1='on') @ kc*amount(members_0_0)", ("kc",)),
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
             _rate_of("PopulationTransition", "k", "k", based_on="mass_action"), {}, {}),
            # A control row before a composed step drives the composite.
            ([(("x: D0 inhibits A", "y: A becomes B", "z: B becomes C"), "fold")],
             _rate_of("PopulationTransition", "k/(1+subj_0)", "k", based_on="mass_action"),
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
              ("l: X binds S", "indra_default")], _rate_of("DecreaseAmount", "k", "k"),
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
            # D read rising in the claim's rule but sequestering E in another: with no net rate,
            # nothing is claimed, not the written rate's sign.
            ([(("x: D activates E", "r: E phosphorylates B at T1"), "joint")], _joint_scheme(
                "Phosphorylation", "enz_1(subj_0=None) + sub_1(mod_1='off') >> enz_1(subj_0=None) + "
                "sub_1(mod_1='on') @ kc*amount(subj_0)/(K + amount(subj_0))\nsubj_0(enz_1=None) + "
                "enz_1(subj_0=None) | subj_0(enz_1=1) % enz_1(subj_0=1) @ kf, kr", "kc", "K", "kf", "kr"),
             {"activated_by_0": "modulated_by"}, {}),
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
             {"inhibited_by": ["SOS1"]}, {"inhibited_by_0": "activated_by"}, {}),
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
        ]],
    # round sixteen
    *[(rows, [definition], {"implied": implied, "derived": derived})
      for rows, definition, implied, derived in [
            # A `|` line written product-first still makes the last row's claim with its subject.
            ([(("x: D inhibits E3", "p: E3 decreases X"), "joint")], _joint_scheme(
                "DecreaseAmount", "None | obj_1() @ ks, kd*amount(subj_1)/(1+amount(subj_0))", "ks",
                "kd"), {"inhibited_by": ["D"], "activated_by": ["E3"]}, {}),
            # A link driving no way is no way of its row: EGF drives SHC's phosphorylation through
            # the receptor's autophosphorylation, though that row writes EGFR unbound to EGF.
            ([(("b: EGF binds EGFR", "t: EGFR{!EGF} autophosphorylates at Y1068",
                "p: EGFR{pY1068} phosphorylates SHC at Y317"), "fold")],
             _rate_of("Phosphorylation", "k*members_0_0/(K+members_0_0)", "k", "K"),
             {"activated_by": ["EGF"]}, {}),
            # The substrate's synthesis makes no form on the degradation's way: NUTLIN is read on
            # the ubiquitination, P53 held unmodified.
            ([(("x: NUTLIN inhibits MDM2", "d: MDM2 decreases P53"), "joint")], _joint_scheme(
                "DecreaseAmount", "obj_1(ub='n') >> obj_1(ub='y') @ ku*amount(subj_1)/(1+amount("
                "subj_0))\nobj_1(ub='y') >> None @ kd\nNone >> obj_1() @ ks", "ku", "kd", "ks"),
             {"inhibited_by": ["NUTLIN"], "activated_by": ["MDM2"]}, {}),
            # A row turning two molecules, one spent on the other, lowered by one putting back the
            # one it spends.
            ([(("x: X activates K", "r: K{activity:on} + C{activity:off} -> K{activity:off} + "
                "C{activity:on}"), "fold"), ("z: L activates K", "indra_default")],
             _rate_of("Conversion", "k*(1+subj_0)", "k", based_on="mass_action"),
             {"inhibited_by": ["X"]}, {"inhibited_by_0": "activated_by"}),
        ]],
    # round eighteen: a `|` line making the last row's claim product-first is turned round: D
    # read on the claim's own half.
    ([(("x: D inhibits K", "p: K phosphorylates S at S1"), "joint")], [_joint_scheme(
        "Phosphorylation", "enz_1() + sub_1(mod_1='on') | enz_1() + sub_1(mod_1='off') @ kq, "
        "kc/(1+amount(subj_0))", "kq", "kc")], {"implied": {"inhibited_by": ["D"]}, "derived": {}}),
    # round twenty-one: a phosphatase undoing a removal chain's step lowers it.
    ([(("k: K phosphorylates S at S1", "p: P dephosphorylates S at S1", "d: S{pS1} is degraded"),
       "fold")], [_rate_of("DecreaseAmount", "k/(1+enz_1)", "k")],
     {"implied": {"activated_by": ["K"], "inhibited_by": ["P"]}}),
    # round twenty-three: a folded phosphatase is a way back on the scheme path too.
    ([(("d: DUSP6 dephosphorylates ERK at T185", "m: MEK phosphorylates ERK at T185"), "joint")],
     [_joint_scheme("Phosphorylation", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on')"
                    " @ kc/(1+amount(enz_0)/K)", "kc", "K")],
     {"implied": {"inhibited_by": ["DUSP6"]}}),
    # round twenty-two: a phosphatase undoing the last row is no product feedback on a rate.
    ([(("d: DUSP6 dephosphorylates ERK at T185", "m: MEK phosphorylates ERK at T185"), "fold")],
     [_rate_of("Phosphorylation", "k*enz_1/(1+enz_0/K)", "k", "K")],
     {"implied": {"inhibited_by": ["DUSP6"]}}),
    # round twenty-two: a folded row undoing another folds nothing away: USP7 read on MDM2's
    # step beside P53's synthesis, on the scheme path and the rate path.
    ([(("u: MDM2 ubiquitinates P53 at K48", "b: USP7 deubiquitinates P53 at K48",
        "d: P53{ubK48} is degraded"), "fold"), ("l: P53 is produced", "indra_default")],
     [_rate_of("DecreaseAmount", "k*enz_0/(1+enz_1)", "k")],
     {"implied": {"activated_by": ["MDM2"], "inhibited_by": ["USP7"]}}),
    # round seventeen: P53 held as it is made new, though a deubiquitinase makes it too.
    ([(("x: NUTLIN inhibits MDM2", "d: MDM2 decreases P53"), "joint")], [_joint_scheme(
        "DecreaseAmount", "obj_1(ub='n') | obj_1(ub='y') @ ku*amount(subj_1)/(1+amount(subj_0)), "
        "kdub\nobj_1(ub='y') >> None @ kd\nNone >> obj_1() @ ks", "ku", "kdub", "kd", "ks")],
     {"implied": {"inhibited_by": ["NUTLIN"], "activated_by": ["MDM2"]}, "derived": {}}),
    # round seventeen: a catalyst turns nothing: X acts on C's turn alone.
    ([(("x: X inhibits C", "r: C{activity:off} -> C{activity:on} by K{activity:on}"), "fold"),
      ("z: L activates K", "indra_default")],
     [_rate_of("Conversion", "k/(1+subj_0)", "k", based_on="mass_action")],
     {"implied": {"inhibited_by": ["X"]}, "derived": {}}),
    # round seventeen: a binding's catalyst link written both ways is both ways, not no way.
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
        ([(("c: A -> A{pS1}", "k: K phosphorylates A at S2",
            "p: A{pS1, pS2} phosphorylates T at Y1"), "fold")],
         _rate_of("Conversion+Phosphorylation+Phosphorylation", "k*obj_from_0_0", "k"),
         {"activated_by": ["K", "A"]}),
        # A binding cascade: no path through a binding and its own undoing.
        ([(("a: EGF binds EGFR", "b: GRB2 binds EGFR{!EGF}",
            "p: GRB2{!EGFR} phosphorylates S at S1"), "fold")],
         _rate_of("Phosphorylation", "k*members_0_0", "k"), {"activated_by": ["EGF"]}),
        # A row taking what another turns it to reads that row's product: m moves FOXO{-pT24}.
        ([(("a: AKT phosphorylates FOXO at T24", "m: FOXO{-pT24} moves from cytoplasm to nucleus",
            "t: FOXO{@nucleus} increases G"), "fold")],
         _rate_of("IncreaseAmount", "k*agent_1/(1+enz_0/K)", "k", "K"),
         {"inhibited_by": ["AKT"], "activated_by": ["FOXO"]}),
        # A binding holding back what the last row takes, as a rate or a joint scheme.
        ([(("b: IKB binds NFKB", "m: NFKB{~IKB} moves from cytoplasm to nucleus"), "fold")],
         _rate_of("Translocation", "k/(1+members_0_0)", "k"), {"inhibited_by": ["IKB"]}),
        ([(("b: IKB binds NFKB", "m: NFKB{~IKB} moves from cytoplasm to nucleus"), "joint")],
         _joint_scheme("Translocation", "agent_1(loc='cytoplasm') >> agent_1(loc='nucleus') @ "
                       "k/(1+amount(members_0_0))", "k"), {"inhibited_by": ["IKB"]}),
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
         {"activated_by": ["K"], "inhibited_by": ["K"]}, {"inhibited_by_0": "activated_by"}),
        (("p: P dephosphorylates M at S1", "k: K phosphorylates M at S1",
          "r: M phosphorylates A at S2"), [], "k*enz_1*enz_0",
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
           f"k*enz_2/(1+members_0_{rows.index('b: IKB binds NFKB')})", {"inhibited_by": ["IKB"]})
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
        (("c: A -> A{pS1}", "k: K phosphorylates A at S2", "p: A{pS1, pS2} phosphorylates T at Y1"),
         [], "Phosphorylation", "k*enz_1", {"activated_by": ["K"]}),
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
         [("l: L phosphorylates K at S5", "indra_default")], "Phosphorylation", "k*subj_0*enz_1",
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
         "Conversion", "k*subj_0", {"based_on": "mass_action"}, {"activated_by": ["CASP8"]}),
        # A folded catalyst read as its making rows take it, as read in turn: primed, moved.
        (("a: A phosphorylates M{@cytoplasm} at S5", "v: M{pS5} moves from cytoplasm to nucleus",
          "k: K phosphorylates M{pS5, @nucleus} at S1", "p: M{pS1} phosphorylates E at S1"),
         "Phosphorylation", "k*enz_0*enz_2", {}, {"activated_by": ["A", "K"]}),
        (("a: LATS1 phosphorylates YAP1 at S127", "y: YWHAB binds YAP1{pS127}",
          "m: YAP1{~YWHAB} moves from cytoplasm to nucleus"), "Translocation",
         "k/(1+enz_0/K)/(1+members_0_1/K)", {}, {"inhibited_by": ["LATS1", "YWHAB"]}),
    ]],
    # rounds twenty-six and twenty-seven: a second source of the last row's product raises it, read
    # or, a subject the rate reads nowhere, entering the reaction.
    *[([(rows, "fold"), *apart], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)])],
       {"implied": implied}) for rows, apart, stype, rate, implied in [
        *[((row, "p: K phosphorylates S at S1"), [], "Phosphorylation", "k*enz_1",
           {"activated_by": [row[3]]})
          for row in ("c: U increases S{pS1}", "j: J phosphorylates S at S1")],
        (("x: X inhibits EGFR", "a: EGF inhibits EGFR"), [("l: L activates EGFR", "indra_default")],
         "Inhibition", "k*subj_1*(1+subj_0/K)", {"activated_by": ["X"]}),
        (("y: Y activates S", "x: X activates S"), [], "Activation", "k*subj_1*subj_0",
         {"activated_by": ["Y"]}),
        (("h: H is a GEF for RAS", "s: SOS is a GEF for RAS"), [], "Gef", "k*gef_1*gef_0",
         {"activated_by": ["H"]}),
    ]],
    # round twenty-eight: a second producer, a degrader competing with a conversion, a phosphatase
    # of the last row's site, a drug holding the target the next row asks free of it, a folded
    # catalyst in the state it starts in, and a row driving the last both ways, directly and by a
    # path.
    *[([(rows, "fold")], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)])],
       {"implied": implied, "derived": derived})
      for rows, stype, rate, implied, derived in [
        (("c: CTNNB1 increases MYC", "u: STAT3 increases MYC"), "IncreaseAmount", "k",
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
        (("c: S{pS1} -> S{-pS1} + Y by E", "y: Y activates K", "p: K phosphorylates S at S1"),
         "Phosphorylation", "k*subj_0", {"modulated_by": ["E"]}, {"modulated_by_0": "activated_by"}),
    ]],
    ([(("j: J phosphorylates S at S1", "p: K phosphorylates S at S1"), "joint")],
     [_scheme("Phosphorylation", "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ "
              "kc*amount(enz_0)", "kc", policy="joint")], {"implied": {"activated_by": ["J"]}}),
    # A homodimer holding S from the kinase that takes it alone: S, its only cause, lowers the rate.
    ([(("b: S binds S", "r: K phosphorylates S{~S} at S1"), "fold")],
     [_rate_of("Phosphorylation", "k/(1+members_0_0/K)", "k", "K")], {"derived": {}}),
    # A drug bound to the kinase a step up, only the free kinase acting: its total held, the drug
    # moving its free part.
    ([(("x: VEMURAFENIB inhibits BRAF", "r: BRAF phosphorylates MEK at S218",
        "p: MEK{pS218} phosphorylates ERK at T185"), "joint")],
     [_scheme("Phosphorylation", "subj_0(enz_1=None) + enz_1(subj_0=None) | subj_0(enz_1=1) % "
              "enz_1(subj_0=1) @ kon, koff\nenz_1(subj_0=None) + sub_2(mod_2='off') >> "
              "enz_1(subj_0=None) + sub_2(mod_2='on') @ kc", "kc", "kon", "koff", policy="joint")],
     {"implied": {"inhibited_by": ["VEMURAFENIB"], "activated_by": ["BRAF"]}}),
    ([(("x: VEMURAFENIB inhibits BRAF", "r: BRAF phosphorylates MEK at S218",
        "p: S -> T by MEK{pS218}"), "joint")],
     [_scheme("Conversion", "subj_0(enz_1=None) + enz_1(subj_0=None) | subj_0(enz_1=1) % "
              "enz_1(subj_0=1) @ kon, koff\nenz_1(subj_0=None) + obj_from_0_2() >> "
              "enz_1(subj_0=None) + obj_to_0_2() @ kc", "kc", "kon", "koff", policy="joint")],
     {"implied": {"inhibited_by": ["VEMURAFENIB"], "activated_by": ["BRAF"]}}),
    # round twenty-nine: second sources, and a loss of what the reaction does not have.
    (*_folded(("a: GLC + ATP -> G6P + ADP by HK1", "b: GLC -> G6P by HK2"), "k*(1+subj_0/subj_1)"),
     {"implied": {"activated_by": ["HK1"]}}),
    (*_folded(("a: GLC -> G6P by HK1", "b: GLC -> G6P by HK2"), "k*(1+subj_0/subj_1)"),
     {"implied": {"activated_by": ["HK1"]}}),
    (*_folded(("a: T decreases M", "b: U decreases M"), "k*(1+subj_0/subj_1)"),
     {"implied": {"activated_by": ["T"]}}),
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
    # round twenty-nine: a homodimer of the enzyme.
    (*_folded(("b: EGFR binds EGFR", "t: EGFR{!EGFR} autophosphorylates at Y1068"), "k*enz"),
     {"implied": {}}),
    (*_folded(("b: E binds E", "p: E{~E} phosphorylates S at S1"), "k*members_0_0"),
     {"implied": {"inhibited_by": ["E"]}, "derived": {"inhibited_by_0": "activated_by"}}),
    (*_folded(("b: S binds S", "r: K phosphorylates S{~S} at S1"), "k/(1+members_0_0/K)"),
     {"implied": {}}),
    # round twenty-nine: an input driving both ways; an active form made new.
    (*_folded(("b: D phosphorylates S at S1", "a: D binds K", "p: K{~D} phosphorylates S at S1"),
     "k*enz_0"), {"implied": {"modulated_by": ["D"]}}),
    (*_folded(("c: PROCASP3 -> CASP3 by CASP8", "x: XIAP inhibits CASP3",
     "z: PARP -> CPARP by CASP3"), "k*subj_0/(1+subj_1/K)"),
     {"implied": {"activated_by": ["CASP8"], "inhibited_by": ["XIAP"]}}),
    # round twenty-nine: a read of the last row's own product; a complex given back changed; steps
    # in any order.
    (*_folded(("a: A -> B", "c: B -> C"), "k/(1+obj_to_0_1/K)"), {}),
    (*_folded(("a: E + S -> ES", "d: ES -> E + S{pS1}"), "k"), {}),
    (*_folded(("a: A becomes S", "b: L phosphorylates S at S5", "c: S is phosphorylated at T2"),
     "k"), {}),
    # round twenty-nine: a catalyst folded away, its inputs standing for it.
    (*_folded(("m: M moves from cytoplasm to nucleus", "r: M{@nucleus} phosphorylates E at S1"),
     "sub_1(mod_1='off') >> sub_1(mod_1='on') @ k*amount(agent_0)", policy="joint"),
     {"implied": {"activated_by": ["M"]}}),
    (*_folded(("m: TF moves from cytoplasm to nucleus", "t: TF{@nucleus} increases G"),
     "None >> obj_1() @ k*amount(agent_0)", policy="joint"), {"implied": {"activated_by": ["TF"]}}),
    (*_folded(("r: RAF phosphorylates MEK at S218", "m: MEK{pS218} phosphorylates ERK at T185"),
     "enz_0(sub_1=None) + sub_1(enz_0=None, mod_1='off') | enz_0(sub_1=1) "
     "% sub_1(enz_0=1, mod_1='off') @ kon, koff\nenz_0(sub_1=1) "
     "% sub_1(enz_0=1, mod_1='off') >> enz_0(sub_1=None) + sub_1(enz_0=None, mod_1='on') "
     "@ k", policy="joint"), {}),
    (*_folded(("x: RAS activates RAF", "r: RAF phosphorylates MEK at S218",
     "m: MEK{pS218} phosphorylates ERK at T185"),
     "subj_0(enz_1=None) + enz_1(subj_0=None) | subj_0(enz_1=1) % enz_1(subj_0=1) "
     "@ kon, koff\nenz_1(subj_0=1) % subj_0(enz_1=1) + sub_2(mod_2='off') "
     ">> enz_1(subj_0=1) % subj_0(enz_1=1) + sub_2(mod_2='on') @ k", policy="joint"), {}),
    (*_folded(("r: BRAF phosphorylates MEK at S218", "z: A -> nothing by MEK{pS218}"),
     "enz_0() + obj_from_0_1() >> enz_0() @ k", policy="joint"),
     {"implied": {"activated_by": ["BRAF"]}}),
    # round twenty-nine: what the rows feed on, what a binding acts on and a catalyst folded away
    # are no inputs to be read, but signed where a rate or a scheme reads them.
    (*_folded(("a: A + Y -> B by U", "p: B phosphorylates S at S1"),
     "k*subj_0*obj_from_0_0/(1+obj_from_1_0)"),
     {"implied": {"activated_by": ["U", "A", "Y"]}, "derived": {"activated_by_2": "inhibited_by"}}),
    (*_folded(("b: D binds RAF", "p: RAF{~D} phosphorylates S at S1"),
     "k/(1+members_1_0)/(1+members_0_0)"), {"implied": {"inhibited_by": ["D"],
     "activated_by": ["RAF"]}, "derived": {"activated_by_0": "inhibited_by"}}),
    (*_folded(("b: D binds RAF", "r: RAF{~D} phosphorylates MEK at S218",
     "p: MEK{pS218} phosphorylates ERK at T185"), "sub_2(mod_2='off') >> sub_2(mod_2='on') "
     "@ k*amount(members_1_0)*amount(enz_1)/(1+amount(members_0_0))", policy="joint"),
     {"implied": {"inhibited_by": ["D"], "activated_by": ["RAF", "RAF"]}, "derived": {}}),
    (*_folded(("s: GRB2 binds SOS", "g: SOS{!GRB2} is a GEF for RAS"),
     "ras_1(gtpbound='inactive') >> ras_1(gtpbound='active') "
     "@ k*amount(members_0_0)/(1+amount(members_1_0)/K)", policy="joint"),
     {"implied": {"activated_by": ["GRB2", "SOS"]}, "derived": {"activated_by_1": "inhibited_by"}}),
    (*_folded(("m: K phosphorylates M at S1", "r: M{pS1} phosphorylates E at S1"),
     "sub_1(mod_1='off') >> sub_1(mod_1='on') @ k*amount(enz_0)*amount(sub_0)", policy="joint"),
     {"implied": {"activated_by": ["K", "M"]}, "derived": {}}),
    # An input of three rows driving the reaction both ways (S, by its claims) is signed by none.
    *[(*_folded(("x: S inhibits K", "y: S activates J", "z: J activates K",
                 "p: K phosphorylates S at S1"), law),
       {"implied": {"activated_by": ["J"]}, "derived": {}})
      for law in ("k*(1+sub)*(1+obj_1)", "k/(1+sub)*(1+obj_1)")],
    # X reaches the last row through a phosphatase, by the phosphatase's direct effect.
    (*_folded(("x: X activates P", "d: P dephosphorylates S at S1", "p: K phosphorylates S at S1"),
     "k/(1+subj_0*enz_1)"), {"implied": {"inhibited_by": ["X", "P"]}, "derived": {}}),
    # Two steps as near the last row compose in the order they feed, whichever is joined first.
    (*_folded(("b: L phosphorylates S at S5", "a: A becomes S", "c: S is phosphorylated at T2"),
     "k"), {"implied": {"activated_by": ["L"]}, "derived": {}}),
    # What a binding acts on, in the reaction: its own read claims nothing.
    (*_folded(("b: IKB binds NFKB", "m: NFKB{~IKB} moves from cytoplasm to nucleus"),
     "k*(1+members_1_0/K)/(1+members_0_0/K)"), {"implied": {"inhibited_by": ["IKB"]},
     "derived": {}, "ways": {}}),
    # round thirty: a step's enzyme a catalyst of the composite's rule, as a rate builds it.
    *[(*_folded(rows, law, policy="joint"), {"implied": {"activated_by": enzymes}, "derived": {}})
      for rows, law, enzymes in [
        (("p: IKK phosphorylates IKB at S32", "d: IKB{pS32} is degraded"),
         "enz() + sub_0(mod_0='off') >> enz() @ k", ["IKK"]),
        (("a: GLC -> G6P by HK1", "b: G6P -> F6P by GPI"),
         "subj_0() + subj_1() + obj_from_0_0() >> subj_0() + subj_1() + obj_to_0_1() @ k",
         ["HK1"]),
        (("j: J phosphorylates S at S1", "k: K phosphorylates S{pS1} at S2"),
         "enz_0() + enz_1() + sub_0(mod_0='off', mod_1='off') >> "
         "enz_0() + enz_1() + sub_0(mod_0='on', mod_1='on') @ k", ["J"]),
        (("a: GLC + ATP -> G6P + ADP by HK1", "b: G6P -> F6P by GPI",
          "c: F6P + ATP -> F16BP + ADP by PFKL"),
         "obj_from_0_0() + obj_from_1_0() + obj_from_1_0() >> obj_to_0_2() + obj_to_1_0() + "
         "obj_to_1_0() @ k*amount(subj_0)*amount(subj_1)*amount(subj_2)", ["HK1", "GPI", "PFKL"])]],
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
    (*_folded(("a: E + S -> ES", "d: ES -> E + P", "p: P phosphorylates M at S2"),
              "sub(mod_2='off') >> sub(mod_2='on') @ k*amount(obj_from_0_0)*amount(obj_from_1_0)",
              policy="joint", apart=[("w: E phosphorylates W at S1", "indra_default")]),
     {"implied": {"activated_by": ["E", "S"]}}),
    # round thirty: an input the rules only bind: not shown, so said.
    (*_folded(("x: S activates K", "p: K phosphorylates S at S1"),
              "enz_1(s=None) + sub_1(mod_1='off', k=None) >> enz_1(s=None) + sub_1(mod_1='on', k=None)"
              " @ k\nenz_1(s=None) + sub_1(mod_1='off', k=None) | enz_1(s=1) % sub_1(mod_1='off', k=1)"
              " @ kon, koff", policy="joint"), {"ways": {"S": None}}),
    # round thirty: an intermediate steps up, or the catalyst under a folded row's role, signed as
    # its rows are.
    *[(*_folded(rows, law, policy=policy), {"implied": implied, "derived": derived})
      for rows, law, policy, implied, derived in [
        (("a: RAF phosphorylates MEK at S218", "b: MEK{pS218} phosphorylates ERK at T185",
          "p: ERK{pT185} phosphorylates RSK at S380"),
         "sub_2(mod_2='off') >> sub_2(mod_2='on') @ k*amount(enz_0)/(1+amount(sub_0))", "joint",
         {"activated_by": ["RAF", "MEK"]}, {"activated_by_1": "inhibited_by"}),
        (("a: X phosphorylates M at S7", "b: M{pS7} inhibits K", "p: K phosphorylates S at S1"),
         "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') "
         "@ k*(1+amount(sub_0))/(1+amount(enz_0))", "joint",
         {"inhibited_by": ["X", "M"]}, {"inhibited_by_1": "activated_by"}),
        *[(("m: M phosphorylates K at S9", "p: K{-pS9} phosphorylates S at S1"), law, "fold",
           {"inhibited_by": ["M"], "activated_by": ["K"]}, derived) for law, derived in [
               ("k/(1+enz_0)/(1+sub_0)", {"activated_by_0": "inhibited_by"}),
               ("k/(1+enz_0)/(1+enz_1)", {"activated_by_0": "inhibited_by"}),
               ("k/(1+enz_0)*(1+sub_0)", {})]],
        # An input that feeds a conversion too, by both its rows; two inputs a bond tells apart.
        (("x: A activates K", "a: A -> B by U", "i: B inhibits K", "p: K phosphorylates S at S1"),
         "k/(1+subj_1/K)/(1+subj_0)", "fold", {"modulated_by": ["A"], "inhibited_by": ["U"]},
         {"modulated_by_0": "inhibited_by"})]],
    (*_folded(("x: D{~X} activates K", "y: D{!X} inhibits K", "p: K phosphorylates S at S1"),
              "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') "
              "@ k*amount(subj_0)*(1+amount(subj_1)/K)", policy="joint",
              apart=[("b: D binds X", "indra_default")]),
     {"implied": {"activated_by": ["D"], "inhibited_by": ["D"]},
      "derived": {"inhibited_by_0": "activated_by"}}),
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
    # round thirty: D, beside an input the reaction takes whose rows sign it both ways.
    (*_folded(("x: S inhibits K", "y: S activates J", "z: J activates K", "d: D inhibits K",
               "p: K phosphorylates S at S1"),
              _substrate_scheme(on="kon/(1+{S})*(1+amount(obj_1))", cat="k*(1+amount(subj_3))").replace(
                  "enz_1", "enz_4").replace("sub_1", "sub_4").replace("mod_1", "mod_4"),
              policy="joint"),
     {"implied": {"activated_by": ["J"], "inhibited_by": ["D"]},
      "derived": {"inhibited_by_0": "activated_by"}}),
    # round thirty: D, which only binds the R a rate reads, by what it leaves free.
    (*_folded(("x: D inhibits R", "r: R{~D} activates K", "p: K phosphorylates S at S1"),
              "subj_0(subj_1=None) + subj_1(subj_0=None) | subj_0(subj_1=1) % subj_1(subj_0=1) "
              "@ kon, koff\nenz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') "
              "@ k*amount(subj_1)", policy="joint", apart=[("b: D binds R", "indra_default")]),
     {"implied": {"inhibited_by": ["D"], "activated_by": ["R"]}, "derived": {}}),
    # round thirty: a removal read by the rate, the molecule seeded and made by nothing.
    (*_folded(("a: X decreases M", "p: M increases G"),
              "None >> obj_1() @ k*amount(subj_1)/(1+amount(subj_0))", policy="joint"),
     {"implied": {"inhibited_by": ["X"], "activated_by": ["M"]}, "derived": {}}),
    # round thirty: an enzyme the scheme uses up, held at its amount as the substrate is.
    *[(*_folded(("x: R activates K", "p: K phosphorylates S at S1"), law, policy="joint"),
       {"implied": {"activated_by": ["R"]}, "derived": {}}) for law in (
        "enz_1() + sub_1(mod_1='off') >> sub_1(mod_1='on') @ k*amount(subj_0)",
        "enz_1(sub_1=None) + sub_1(mod_1='off', enz_1=None) >> "
        "enz_1(sub_1=1) % sub_1(mod_1='off', enz_1=1) @ kon*amount(subj_0)\n"
        "enz_1(sub_1=1) % sub_1(mod_1='off', enz_1=1) >> sub_1(mod_1='on', enz_1=None) @ k")],
    # round thirty: M, whose loss is folded away, read, may be lost by another row too.
    (*_folded(("d: X decreases M", "p: M phosphorylates E at S1"), "k*enz_1/(1+subj_0)",
              apart=[("u: U decreases M", "indra_default")]),
     {"implied": {"inhibited_by": ["X"], "activated_by": ["M"]}, "derived": {}}),
    # round thirty: the catalyst a folded row uses up, read in the form the last row writes.
    (*_folded(("a: K -> R by J", "z: K{~D} phosphorylates S at S1"),
              "k/(1+obj_from_0)/(1+subj_0)", apart=[("y: D binds K", "indra_default")]),
     {"implied": {"inhibited_by": ["J"], "activated_by": ["K"]},
      "derived": {"activated_by_0": "inhibited_by"}}),
    # round thirty: a catalyst of both steps and a source in a scheme, what each folded row takes
    # lost with it.
    (*_folded(("a: A -> B", "b: B -> C"), "obj_from_0() >> obj_to_1() @ k", policy="joint"),
     {"implied": {}}),
    (*_folded(("a: A -> B by U", "b: B -> C by U"),
              "subj() + obj_from_0() >> subj() + obj_to_1() @ k", policy="joint"), {"implied": {}}),
    (*_folded(("a: S -> P by J", "b: S -> P by K"),
              "obj_from() >> obj_to() @ k*amount(subj_1)*(1+amount(subj_0))", policy="joint",
              apart=[("u: U increases S", "indra_default")]),
     {"implied": {"activated_by": ["J", "K"]}, "derived": {}}),
    # round thirty: a second source from the reaction's substrate, in a form of it, with another
    # beside it, or making the product from nothing.
    *[(*_folded((a, b), "k*(1+subj_0)", apart=[("f: F phosphorylates S at S5", "indra_default")]),
       {"implied": {"activated_by": ["J"]}, "derived": {}}) for a, b in [
        ("a: S{pS5} -> P by J", "b: S -> P by K"), ("a: S -> P by J", "b: S{pS5} -> P by K"),
        ("a: S + A -> P by J", "b: S -> P by K"), ("a: S -> P + X by J", "b: S -> P by K"),
        ("a: J increases P", "b: S -> P by K")]],
    # round thirty: what a phosphatase beside the kinase puts back is S, which other rows act on.
    (*_folded(("p: PP1 dephosphorylates S at S1", "k: K phosphorylates S at S1"),
              "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ k/(1+amount(enz_0))",
              policy="joint", apart=[("o: J phosphorylates S{-pS1} at S5", "indra_default")]),
     {"implied": {"inhibited_by": ["PP1"]}, "derived": {}}),
    # round thirty: D binds the R the rate reads, so neither is signed alone.
    (*_folded(("x: D inhibits K", "r: R activates K", "p: K phosphorylates S at S1"),
              "subj_0(subj_1=None) + subj_1(subj_0=None) | subj_0(subj_1=1) % subj_1(subj_0=1) "
              "@ kon, koff\nenz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') "
              "@ k*amount(subj_1)*amount(subj_0)", policy="joint"),
     {"implied": {"inhibited_by": ["D"], "activated_by": ["R"]},
      "derived": {"inhibited_by_0": "modulated_by", "activated_by_0": "modulated_by"}}),
    # round thirty: K, read only, by every row it acts in, in a scheme as in a rate.
    *[(*_folded(("a: K -> R by J", "r: R inhibits S", "z: K phosphorylates S at S1"), law,
                policy=policy),
       {"implied": {"inhibited_by": ["J"], "modulated_by": ["K"]},
        "derived": {"modulated_by_0": "activated_by"}}) for policy, law in [
        ("fold", "k*enz/(1+subj_0)"),
        ("joint", "sub_2(mod_2='off') >> sub_2(mod_2='on') @ k*amount(enz)/(1+amount(subj_0))")]],
    # round thirty: A taken back free by a rule, its bound form held by the next.
    (*_folded(("a: A -> B by U", "p: B phosphorylates S at S1"),
              "subj_0(a=None) + sub_1(mod_1='off') >> subj_0(a=None) + sub_1(mod_1='on') @ k\n"
              "obj_from_0(u=None) + subj_0(a=None) | obj_from_0(u=1) % subj_0(a=1) @ kon, koff",
              policy="joint"),
     {"implied": {"activated_by": ["U", "A"]}, "derived": {"activated_by_1": "inhibited_by"}}),
    # round thirty: S{pS5}, which the rules only bind and J's input reads, is no input of its own.
    (*_folded(("j: J phosphorylates S at S5", "x: S{pS5} activates K",
               "p: K phosphorylates S at S1"),
              "enz_2(s=None) + sub_2(mod_2='off', k=None) >> enz_2(s=None) + sub_2(mod_2='on', k=None)"
              " @ k*amount(enz_0)\nenz_2(s=None) + sub_2(mod_2='off', k=None) | "
              "enz_2(s=1) % sub_2(mod_2='off', k=1) @ kon, koff", policy="joint"),
     {"implied": {"activated_by": ["J"]}, "ways": {}}),
    # round thirty: a rate that can go negative, or pass a pole, has no direction for S either.
    *[(*_folded(("x: S activates K", "p: K phosphorylates S at S1"), law), {"ways": {"S": None}})
      for law in ("k*(K-subj_0)", "k/(K-subj_0)")],
    # round thirty: a rule making what a second source makes too, the last row's own product.
    (*_folded(("j: J phosphorylates S at S1", "x: S inhibits K", "p: K phosphorylates S at S1"),
              "enz_2() + sub_2(mod_2='off') >> enz_2() + sub_2(mod_2='on') "
              "@ k*(1+amount(enz_0))/(1+amount(subj))", policy="joint"),
     {"implied": {"modulated_by": ["J"]}}),
    # round thirty-one: an autophosphorylation docked on, a row fed with no subject, a scheme of
    # the composite, a binding's target, a catalyst binding its substrate and a co-product, each
    # signed by its rows; an input of a step mass action carries, its read unclaimed.
    *[(*_folded(rows, law, policy=policy), {"implied": implied, "derived": {}, "ways": ways})
      for rows, law, policy, implied, ways in [
        (("a: EGF binds EGFR", "t: EGFR{!EGF} autophosphorylates at Y1068",
          "g: GRB2 binds EGFR{pY1068}", "r: GRB2{!EGFR} phosphorylates SOS at S1"),
         "k*members_0_0", "fold", {"activated_by": ["EGF"]}, {}),
        (("a: AGT -> ANG1 by REN", "b: ANG1 -> ANG2", "x: ANG2 activates AGTR1",
          "p: AGTR1 phosphorylates JAK2 at Y1007"), "k*enz*subj_0", "fold",
         {"activated_by": ["REN", "AGTR1"]}, {}),
        (("a: G6P + NADP -> PGL + NADPH by G6PD", "b: GSSG + NADPH -> GSH + NADP by GSR"),
         "subj_0() + subj_1() + obj_from_0_0() + obj_from_0_1() >> subj_0() + subj_1() + "
         "obj_to_0_0() + obj_to_0_1() @ k", "joint", {"activated_by": ["G6PD"]}, {}),
        (("i: IKBA binds NFKB", "k: IKK phosphorylates IKBA{!NFKB} at S32",
          "d: IKBA{pS32} is degraded", "m: NFKB{~IKBA} moves from cytoplasm to nucleus"),
         "k*enz_1/(1+members_0_0/K)", "fold", {"inhibited_by": ["IKBA"], "activated_by": ["IKK"]},
         {}),
        (("a: A1 -> B1", "x: B1 activates E", "p: B1 -> C1 by E"), "k*(1+obj_from_0_0/K)", "fold",
         {}, {"A1": 1}),
        (("p: IKK phosphorylates IKB at S32", "d: IKB{pS32} is degraded"),
         "enz(sub_0=None) + sub_0(mod_0='off', enz=None) | "
         "enz(sub_0=1) % sub_0(mod_0='off', enz=1) @ kon, koff\n"
         "enz(sub_0=1) % sub_0(mod_0='off', enz=1) >> enz(sub_0=None) @ k", "joint",
         {"activated_by": ["IKK"]}, {}),
        (("a: GLC + ATP -> G6P + ADP by HK1", "c: G6P -> F6P by GPI"),
         "subj_0() + subj_1() + obj_from_0_0() + obj_from_1_0() >> subj_0() + subj_1() + "
         "obj_to_0_1() + obj_to_1_0() @ k", "joint", {"activated_by": ["HK1"]}, {}),
        (("a: E + S -> ES", "b: ES -> E + P", "z: P -> Q by F"), "k", "fold", {},
         {"E": 1, "S": 1}),
        (("a: X -> Y", "b: Y -> Z by E"), "subj_1() + obj_from_0() >> subj_1() + obj_to_1() @ k",
         "joint", {}, {"X": 1}),
      ]],
    # round thirty-two: a step's substrate saturating, and a composite's catalyst, read on the
    # whole reaction; a molecule made new beside its taken form; a move with no `from`; a scheme
    # placing what it makes; an autophosphorylation folded; an intermediate's read a scheme
    # using its enzyme up cannot check, said.
    *[(*_folded(rows, law, policy=policy, apart=apart), expect)
      for rows, law, policy, apart, expect in [
        (("a: A1 -> B1", "p: B1 -> C1 by E"), "k*subj_1/(1+obj_from_0_0/K)", "fold", [],
         {"ways": {"A1": 1}}),
        (("a: E + S -> ES", "p: ES -> E + B"), "k", "fold", [], {"ways": {"E": 1, "S": 1}}),
        (("a: E + S -> ES", "d: ES -> E + P"),
         "obj_from_0_0(s=None) + obj_from_1_0(e=None) | "
         "obj_from_0_0(s=1) % obj_from_1_0(e=1) @ kon, koff\n"
         "obj_from_0_0(s=1) % obj_from_1_0(e=1) >> obj_from_0_0(s=None) + obj_to_1_1() @ k",
         "joint", [], {"ways": {"E": 1, "S": 1}}),
        (("a: A{pS1} -> B", "z: B -> A"), "k", "fold",
         [("q: K phosphorylates A at S1", "indra_default")], {"implied": {}}),
        (("t: TF increases P", "m: P moves to nucleus", "r: P{@nucleus} increases G"), "k*subj_0",
         "fold", [], {"implied": {"activated_by": ["TF"]}}),
        (("a: J increases P{@nucleus}", "z: S -> P by K"),
         "subj_1() + obj_from_0_1() >> subj_1() + obj_to_0_1(loc='nucleus') "
         "@ k*(1+amount(subj_0))", "joint",
         [("u: U increases P{@cytoplasm}", "indra_default")], {"implied": {"activated_by": ["J"]}}),
        (("t: R autophosphorylates at Y1", "p: R{pY1} phosphorylates S at S1"), "k*enz", "fold",
         [], {"implied": {"activated_by": ["R"]}}),
        (("a: K phosphorylates B at S5", "x: B{pS5} inhibits E", "p: E phosphorylates B at S1"),
         "enz_2() + sub_2(mod_2='off') >> sub_2(mod_2='on') @ k/(1+amount(enz_0))*(1+amount(sub_2))",
         "joint", [], {"ways": {"B": None}}),
      ]],
    # round thirty-one: a substrate read beside the input among its forms, and a scheme making no
    # rule of the claim: neither signed, so said.
    (*_folded(("x: S{pS5} inhibits K", "p: K phosphorylates S at S1"),
              "k*enz_1*sub_1/(1 + subj_0/K)",
              apart=[("q: Q phosphorylates S at S5", "indra_default")]),
     {"ways": {"S{pS5}": None}}),
    *[(*_folded((f"x: S {verb} K", "p: K phosphorylates S at S1"),
                "enz_1(sub_1=None) + sub_1(mod_1='off', enz_1=None) >> "
                f"sub_1(mod_1='on', enz_1=None) @ {law}", policy="joint"), {"ways": {"S": None}})
      for verb, law in [("inhibits", "k*(1+amount(subj_0))"),
                        ("activates", "k/(1+amount(subj_0))")]],
])
def test_a_chain_builds_as_a_fuzz_round_found_it_should(rows, definitions, expect):
    """Its last row records the inputs ``implied``, the kinds ``derived`` and the readings' ``ways``
    each case gives."""
    emissions = _build(rows, *definitions)
    if expect:
        end = _end(emissions)
        seen = {"implied": _kinds(end), "derived": end.derived,
                "ways": {r["agent"]: r["way"] for r in (end.rate or {}).get("coefficients", ())}}
        assert {k: seen[k] for k in expect} == expect


@pytest.mark.parametrize("verb, rows, scheme, derived", [
    # RAF standing for the folded MEK, D:RAF acting ten times weaker: D lowers the rate.
    ("activates", ("r: RAF phosphorylates MEK at S218", "p: MEK{pS218} phosphorylates ERK at T185"),
     "enz_1(subj_0=None) + sub_2(mod_2='off') >> enz_1(subj_0=None) + sub_2(mod_2='on') @ k\n"
     "enz_1(subj_0=ANY) + sub_2(mod_2='off') >> enz_1(subj_0=ANY) + sub_2(mod_2='on') @ k/10\n"
     "subj_0(enz_1=None) + enz_1(subj_0=None) | subj_0(enz_1=1) % enz_1(subj_0=1) @ kon, koff",
     {"activated_by_0": "inhibited_by"}),
    # R, which D holds, binding K: their steady state has no closed form, so neither is signed.
    *[(verb, ("r: RAF activates K", "p: K phosphorylates S at S1"),
       "enz_2(subj_1=ANY) + sub_2(mod_2='off') >> enz_2(subj_1=ANY) + sub_2(mod_2='on') @ k\n"
       "subj_0(subj_1=None) + subj_1(subj_0=None, enz_2=None) | "
       "subj_0(subj_1=2) % subj_1(subj_0=2, enz_2=None) @ kon, koff\n"
       "subj_1(subj_0=None, enz_2=None) + enz_2(subj_1=None) | "
       "subj_1(subj_0=None, enz_2=1) % enz_2(subj_1=1) @ kon, koff", derived)
      for verb, derived in (
        ("activates", {"activated_by_0": "modulated_by", "activated_by_1": "modulated_by"}),
        ("inhibits", {"inhibited_by_0": "modulated_by", "activated_by_0": "modulated_by"}))],
    # R holding S for K, D holding R: D itself, acted on by no row, is held free, so J is solved.
    ("inhibits", ("r: RAF activates S", "p: K phosphorylates S at S1"),
     "subj_0(subj_1=None) + subj_1(subj_0=None, sub_2=None) | "
     "subj_0(subj_1=1) % subj_1(subj_0=1, sub_2=None) @ kon, koff\n"
     "subj_1(subj_0=None, sub_2=None) + sub_2(subj_1=None) | "
     "subj_1(subj_0=None, sub_2=1) % sub_2(subj_1=1) @ kon, koff\n"
     "enz_2() + sub_2(mod_2='off', subj_1=ANY) >> enz_2() + sub_2(mod_2='on', subj_1=ANY) @ k", {}),
    # RAF, unbound by D, still stands for MEK at its total: a D speeding its binding ERK and
    # slowing its turnover has no one sign; held free, RAF's would read as activating.
    ("inhibits", ("r: RAF phosphorylates MEK at S218", "p: MEK{pS218} phosphorylates ERK at T185"),
     "enz_1(sub_2=None) + sub_2(mod_2='off', enz_1=None) | "
     "enz_1(sub_2=1) % sub_2(mod_2='off', enz_1=1) @ kon*(1+amount(subj_0)), koff\n"
     "enz_1(sub_2=1) % sub_2(mod_2='off', enz_1=1) >> enz_1(sub_2=None) + "
     "sub_2(mod_2='on', enz_1=None) @ k/(1+amount(subj_0))", {"inhibited_by_0": "modulated_by"}),
])
def test_an_input_bound_to_another_is_held_at_its_total(verb, rows, scheme, derived):
    """Round twenty-nine: D:RAF, held at an amount of its own, read as D, so a D that only holds
    RAF back was signed as activating it."""
    rows, definitions = _folded((f"x: D {verb} RAF", *rows), scheme, policy="joint")
    assert _end(_build(rows, *definitions)).derived == derived


def test_signs_are_kept_per_statement_not_per_grounding():
    """round twenty-four: two rows alike but for a name (sharing a grounding), or for the side of a
    conversion a molecule is on, are signed apart."""
    def over(*rows, grounded=()):
        stmts = stmts_from_json([with_defaults(_row(r)["statement"]) for r in rows])
        for agent in (a for s in stmts for a in s.real_agent_list() if a.name in grounded):
            agent.db_refs = {"HGNC": "19383"}
        return tuple(stmts)

    influence._known.clear()
    for target, signs in (("S", ({-1}, {1})), ("S_oe", (set(), {1})), ("S", ({-1}, {1}))):
        got = influence.signs(over(f"x: T inhibits {target}", "p: S phosphorylates T at Y1",
                                   grounded=("S", "S_oe")), ["x", "p"])
        assert [set(s) for s in got] == list(signs)
    for conversion, sign in (("r1: M3 -> M1 + M2 by E", {1}), ("r1: M2 + M3 -> M1 by E", {-1}),
                             ("r1: M3 -> M1 + M2 by E", {1})):
        got = influence.signs(over(conversion, "p: K phosphorylates M2 at S1"), ["r1", "p"])
        assert set(got[0]) == sign


def test_a_degradation_takes_its_partners_and_feeds_nothing():
    """round twenty-eight: `K{!X} is degraded` takes the complex, X with K, so it drains the
    X{!K} the last row acts as; taking A away, `D decreases A` competes with `A -> K` but feeds it
    nothing."""
    def over(*rows):
        return tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in rows]))

    influence._known.clear()
    rows = ("b: X binds K", "d: K{!X} is degraded", "p: X{!K} phosphorylates S at S1")
    assert set(influence.signs(over(*rows), ["b", "d", "p"])[1]) == {-1}
    rows = ("d: D decreases A", "c: A -> K", "r: K phosphorylates E at S1")
    assert [set(s) for s in influence.signs(over(*rows), ["d", "c", "r"])] == [{-1}, {1}, {1}]
    assert influence.fed(over(*rows), ["d", "c", "r"]) == (set(), set(), {"K"})


_E9, _J10 = "e: E phosphorylates K at S9", "j: J phosphorylates K{pS9} at S10"


@pytest.mark.parametrize("rows, signs", [
    # What drains the K a path brought takes back no more than it brought.
    (("a: A -> K by E", "j: J phosphorylates K at S9", "d: D decreases K{pS9}", "p: K"),
     [{1}, {-1}, {-1}]),
    ((_E9, "j: J phosphorylates K{pS9} at S10", "d: D decreases K{pS10}", "p: K"),
     [{1}, {-1}, {-1}]),
    ((_E9, "b: K{pS9} binds L", "d: D decreases K{!L}", "p: K"), [{1}, {-1}, {-1}]),
    ((_E9, "m: K{pS9} moves from cytoplasm to nucleus", "d: D decreases K{@nucleus}",
      "p: K{@cytoplasm}"), [{1}, {-1}, set()]),
    # ... nor gives back the K{-pS9} E used up, by a loss of K that J's K{pS9} escapes.
    ((_E9, _J10, "d: D decreases K{-pS10}", "p: K{-pS9}"), [{-1}, set(), set()]),
    (("a: A -> K by E", "j: J phosphorylates K at S9", "m: K moves from cytoplasm to nucleus",
      "d: D decreases K{pS9, @nucleus}", "p: K{@cytoplasm}"), [{1}, set(), {-1}, set()]),
    # A, given back in another state than it was taken in, is not put back.
    (("j: J phosphorylates A at S1", "a: A{pS1} -> B by U", "b: B -> A by V", "p: A{-pS1}"),
     [{-1, 1}, {1}, {1}]),
    (("a: E + S{pS1} -> ES", "b: ES -> E + S", "p: S{-pS1}"), [{1}, {1}]),
    # Each step of a binding of three is driven by X: less X frees none.
    (("a: X -> Z by E", "b: X binds L binds Y", "p: X{~L}"), [{-1}, {-1}]),
    (("a: L -> X by E", "b: X binds L binds Y", "p: X{~L}"), [{1}, {-1}]),
    (("a: E decreases Y", "b: X binds L binds Y", "p: Y{~X}"), [{-1}, {-1}]),
])
def test_a_path_gives_back_nothing_it_took_and_takes_nothing_it_gave(rows, signs):
    """round thirty."""
    over = tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in (
        *rows[:-1], f"{rows[-1]} phosphorylates Q at S2")]))
    influence._known.clear()
    got = influence.signs(over, [r.partition(":")[0] for r in rows])
    assert [set(s) for s in got[:-1]] == signs


def test_a_chain_reads_its_rows_in_any_order_but_the_last():
    """round twenty-four: a row reads a molecule as the other rows turn it, wherever they are
    written: a control row's object active, a site turned both ways modified; a row taking what
    one row turns it to as that row makes it; neither a form another row degrades, nor a turn back
    onto the row making what the turning row takes."""
    def chained(*rows):
        return influence._chained(tuple(stmts_from_json(
            [with_defaults(_row(r)["statement"]) for r in rows])))

    for rows, last in [
            (("a: AKT phosphorylates FOXO at T24", "m: FOXO{-pT24} moves from cytoplasm to nucleus"),
             "t: FOXO{@nucleus} increases G"),
            (("i: IKK phosphorylates IKB at S32", "d: IKB{pS32} is degraded", "b: IKB binds NFKB"),
             "n: NFKB{~IKB} moves from cytoplasm to nucleus"),
            (("k: RAF phosphorylates MEK at S218", "x: D inhibits RAF"),
             "e: MEK{pS218} phosphorylates ERK at T185"),
            (("p: P dephosphorylates M at S1", "k: K phosphorylates M at S1"),
             "r: M phosphorylates A at S2"),
            (("x: ERK activates RSK", "y: RSK phosphorylates ERK at S1"),
             "z: ERK{pS1} is degraded")]:
        assert str(chained(*rows, last)[-1]) == str(chained(*rows[::-1], last)[-1])
    # round twenty-five: of a loop, the row nearer the last reads the farther; a turnover reads no
    # turn, nor does a row a binding feeds.
    for rows in [("x: ERK activates RSK", "y: RSK phosphorylates ERK at S1"),
                 ("y: RSK phosphorylates ERK at S1", "x: ERK activates RSK")]:
        loop = chained(*rows, "z: ERK{pS1} is degraded")
        assert next(s for s in loop if type(s).__name__ == "Phosphorylation").enz.activity
    turnover = chained("k: K phosphorylates M at S1", "d: M is degraded", "r: M phosphorylates A at S2")
    assert turnover[1].obj.mods == []
    foxo = chained("m: FOXO{-pT24} moves from cytoplasm to nucleus",
                   "a: AKT phosphorylates FOXO at T24", "t: FOXO{@nucleus} increases G")
    assert [m.is_modified for m in foxo[2].subj.mods] == [False]
    ikb = chained("i: IKK phosphorylates IKB at S32", "b: IKB binds NFKB", "d: IKB{pS32} is degraded",
                  "n: NFKB{~IKB} moves from cytoplasm to nucleus")
    assert ikb[1].members[0].mods == []
    raf = chained("k: RAF phosphorylates MEK at S218", "x: D inhibits RAF",
                  "e: MEK{pS218} phosphorylates ERK at T185")
    assert raf[0].enz.activity is not None
    egfr = chained("b: EGF binds EGFR", "t: EGFR{!EGF} autophosphorylates at Y1068",
                   "p: EGFR{pY1068} phosphorylates SHC at Y317")
    assert egfr[0].members[1].mods == []
    m = chained("k: K phosphorylates M at S1", "p: P dephosphorylates M at S1",
                "r: M phosphorylates A at S2")
    assert [x.is_modified for x in m[2].enz.mods] == [True]


def test_a_chain_folds_away_its_complex_and_needs_its_steps_formed():
    """round twenty-five: the complex a binding holding back the last row's molecule folds away is
    seeded from neither member's side; a step folded away needs what it takes formed or seeded."""
    def statements(*rows):
        return [_row(r)["statement"] for r in rows]

    held = statements("b: IKB binds NFKB", "m: NFKB{~IKB} moves from cytoplasm to nucleus")
    for name, (one, other) in (("NFKB_IKB", ("NFKB", "IKB")), ("IKB_NFKB", ("IKB", "NFKB"))):
        seed = Agent(one, bound_conditions=[BoundCondition(Agent(other))])
        with pytest.raises(MechanismError, match=r"folds `(NFKB\{!IKB\}|IKB\{!NFKB\})` away .* "
                                                 rf"seed '{name}' starts it"):
            _chain(held, "k/(1+members_0_0)", seeds=[(name, seed, 1.0)])
    step = statements("k: K phosphorylates M{pS5} at S1", "p: M{pS1} phosphorylates E at S1")
    with pytest.raises(MechanismError, match=r"row 'r1' needs `M\{pS5\}`"):
        _chain(step, "k*enz_0*enz_1")
    seeded = Agent("M", mods=[ModCondition("phosphorylation", "S", "5")])
    assert _end(_chain(step, "k*enz_0*sub_0", seeds=[("M", seeded, 1.0)])).folded == ("r1",)
    with pytest.raises(MechanismError, match=r"row 'k' needs `M\{pS5\}`"):  # a scheme's alike
        _build([(("k: K phosphorylates M{pS5} at S1", "p: M{pS1} phosphorylates E at S1"), "joint")],
               _scheme("Phosphorylation", "enz_0() + sub_1(mod_1='off') >> enz_0() + "
                                          "sub_1(mod_1='on') @ kc", "kc", policy="joint"))


def test_a_chain_takes_its_seeds_as_its_rows_need_them():
    """round twenty-six: a seed of a folded complex is refused from any side and in part; a mutant
    need takes the mutant; two docking sites of one pair are two rules. Round twenty-seven: a
    bound need takes its complex from either side; a loop takes a seed to start it."""
    def statements(*rows):
        return [_row(r)["statement"] for r in rows]

    def seed(name, one, *others):
        return name, Agent(one, bound_conditions=[BoundCondition(Agent(o)) for o in others]), 1.0

    held = statements("b: A binds B binds C", "p: A{!B, !C} phosphorylates S at S1")
    for name, *members in (("ABC_C", "C", "A", "B"), ("BC", "B", "C"), ("CA", "C", "A")):
        with pytest.raises(MechanismError, match=rf"seed '{name}' starts it"):
            _chain(held, "k*members_1_0*members_2_0", seeds=[seed(name, *members)])
    mutant = statements("k: K phosphorylates M{mut:V600E} at S1",
                        "p: M{mut:V600E, pS1} phosphorylates T at Y1")
    with pytest.raises(MechanismError, match=r"row 'r1' needs `M\{mut:V600E\}`"):
        _chain(mutant, "k*enz_0*enz_1", seeds=[("M", Agent("M"), 1.0)])
    v600e = Agent("M", mutations=[MutCondition("600", "V", "E")])
    assert _end(_chain(mutant, "k*enz_0*enz_1", seeds=[("M", v600e, 1.0)])).folded == ("r1",)
    docked = statements("a: GRB2 binds EGFR{pY1068}", "b: GRB2 binds EGFR{pY1173}",
                        "p: GRB2{!EGFR} phosphorylates SOS at S1")
    sites = [(f"E{y}", Agent("EGFR", mods=[ModCondition("phosphorylation", "Y", y)]), 1.0)
             for y in ("1068", "1173")]
    assert _end(_chain(docked, "k*(members_1_0 + members_1_1)", seeds=sites)).folded == ("r1", "r2")
    # round twenty-seven: a bound need seeded from either side; a loop started by a seed; the
    # mutant a folded catalyst is made from read, not wild type.
    bound = statements("k: K phosphorylates M{!X} at S1", "p: M{pS1} phosphorylates A at S1")
    for one, other in (("M", "X"), ("X", "M")):
        assert _end(_chain(bound, "k*enz_0*enz_1", seeds=[seed("MX", one, other)])).folded == (
            "r1",)
    loop = statements("b: Y{pS1} phosphorylates X at S1", "a: X{pS1} phosphorylates Y at S1",
                      "c: Y{pS1} phosphorylates Z at S1", "p: Z{pS1} phosphorylates T at S1")
    started = Agent("Y", mods=[ModCondition("phosphorylation", "S", "1")])
    assert _kinds(_end(_chain(loop, "k*enz_2", seeds=[("Y", started, 1.0)]))) == {
        "activated_by": ["Y"]}
    read = statements("k: K phosphorylates M{mut:V600E} at S1", "p: M{pS1} phosphorylates E at S1")
    text = _chain(read, "k*enz_0*enz_1", seeds=[("M", v600e, 1.0), ("W", Agent("M"), 1.0)],
                  text=True)
    wild = re.search(r"(\w+) is \"M\(V600='WT'", text).group(1)
    assert wild not in next(line for line in text.splitlines() if "_rate :=" in line)


def test_a_joint_scheme_carries_a_step_with_no_subject_as_a_rate_does():
    """round twenty-six: IkB's degradation, its pS32 folded away, carried by the IkB the scheme
    reads, each input signed by its row's claim: IKK up, IkB, holding NF-kB, down."""
    rows = ("i: IKK phosphorylates IKB at S32", "d: IKB{pS32} is degraded", "b: IKB binds NFKB",
            "m: NFKB{~IKB} moves from cytoplasm to nucleus")
    end = _end(_build([(rows, "joint")], _scheme(
        "Phosphorylation+DecreaseAmount+Complex+Translocation",
        "agent_3(loc='cytoplasm') >> agent_3(loc='nucleus') @ k*amount(enz_0)/(1+amount(members_0_2))",
        "k", policy="joint")))
    assert end.folded == ("i", "d", "b") and _kinds(end) == {"activated_by": ["IKK"],
                                                             "inhibited_by": ["IKB"]}
