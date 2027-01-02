"""Chains: rows joined under one scheme, each checked on whether it is refused, and why, what it
builds, and how the inputs its rows give are signed.

``_CORPUS``, ``_BUILDS`` and ``_REFUSED`` keep every chain an earlier check found answered wrongly;
what holds of any chain, however it is told, is under "invariants"."""

from __future__ import annotations

import re
from collections import Counter
from contextlib import nullcontext
from functools import partial
from itertools import permutations, product

import numpy as np
import pytest
from indra.assemblers.pysb import assembler as pysb_assembler
from indra.assemblers.pysb import base_agents, sites
from indra.statements import (
    ActivityCondition,
    Agent,
    BoundCondition,
    ModCondition,
    MutCondition,
    stmts_from_json,
)
from laws import assemble, said
from test_regulation import (
    _PHOS,
    _build,
    _built,
    _chain,
    _end,
    _folded,
    _kinds,
    _rate_of,
    _row,
    _scheme,
    _seeds,
)

from petab_mcp import constraints, influence, notation, schemes
from petab_mcp import mechanisms as M
from petab_mcp.errors import MechanismError, ModelUpdateError
from petab_mcp.statements import Composed, name_key, taken_and_made, with_defaults

_FOXO = [("l: AKT phosphorylates FOXO at T24", "indra_default")]


@pytest.mark.parametrize("rows, definitions, error, match", [
    *[(rows, definitions, MechanismError, match) for rows,definitions,match in [
            # A composed step's product drives no row of its own: it is formed nowhere, so the
            # row it drives leaves no trace.
            ([(("r1: G6P becomes F6P", "r2: F6P activates PFK", "r3: F6P -> FBP by PFK"), "fold")],
             [_rate_of("Conversion", "k", "k")],
             r"row 'r2' folds into its rate with nothing carrying its effect"),
        ]],
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # The last row's own catalyst, read by no row changing something else.
            ([(("c1: E phosphorylates X at S1", "c2: X{pS1} activates S",
               "c3: E phosphorylates S{activity:on} at T2"), "fold")], _PHOS,
             r"row 'c1' folds into its rate with nothing carrying "
                                r"its effect: E, an input of it, is read nowhere"),
        ]],
    *[(rows, [definition], MechanismError, match) for rows,definition,match in [
            # A chain ending in a row that changes nothing.
            ([(("a: R autophosphorylates at Y1", "b: R becomes R"), "fold")],
             _rate_of("PopulationTransition", "k", "k"),
             r"changes nothing its rows take"),
        ]],
    *[(rows, [definition], ModelUpdateError, match) for rows,definition,match in [
            # A kinase beside what puts its form back: folded, nothing forms what that row takes.
            ([(("p: K phosphorylates A at S1", "c: A{pS1} becomes A{-pS1}"), "fold")],
             _rate_of("PopulationTransition", "k*enz", "k"),
             r"takes `A\{pS1\}`, which nothing forms but row 'p', of what the reaction makes"),
        ]],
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
       rf"more of what rows \['{loose}'\]") for rows, kind, rate, parameters, loose in [
        (("d: TRAMETINIB binds MEK", "a: MEK phosphorylates ERK at T185"), "Phosphorylation",
         "k/(1+members_0_0/K)", ("k", "K"), "d"),
        (("b: EGF binds EGFR", "p: EGFR{!EGFR} phosphorylates SHC at Y317"), "Phosphorylation",
         "k*members_0_0", ("k",), "b"),
        (("x: X activates K", "b: K{activity:on} binds L", "k: M phosphorylates K at S1",
          "r: K{pS1} phosphorylates S at T2"), "Phosphorylation", "k*(1+subj_0)*members_1_1*enz_2",
         ("k",), "b"),
        (("x: X activates K", "k: M phosphorylates K at S1", "b: K{activity:on} binds L",
          "r: K{pS1} phosphorylates S at T2"), "Phosphorylation", "k*(1+subj_0)*enz_1*members_1_2",
         ("k",), "b")]],
    # A turn of one activity read onto a row asking another reaches it no way.
    *[([(rows, "fold")], [_rate_of("Phosphorylation", "k*subj_0", "k")], MechanismError,
       r"more of what rows \['x'\]") for rows in [
        ("x: X activates K", "p: K{kinase:off} phosphorylates T at Y1"),
        ("x: U activates M as kinase", "r: M{transcription:off} phosphorylates A at S1")]],
    # Rows the chain turns into one statement are named as the agent wrote them.
    ([(("a: K activates S", "b: S{activity:on} phosphorylates T at Y2",
        "c: S phosphorylates T at Y2"), "fold")], [_rate_of("Phosphorylation", "k*subj", "k")],
     MechanismError, r"rows 'b' and 'c' are one statement once the other rows turn"),
    # A row the library builds no rule for, by its own name.
    ([(("a: K phosphorylates A at S1", "b: A{pS1} moves from cytoplasm"), "fold"),
      ("c: A becomes B", "mass_action")], [_rate_of("Phosphorylation+Translocation", "k", "k")],
     MechanismError, r"row 'b', a Translocation, builds no rule under the library's own entries"),
    ([(("u: nothing -> Y by Z", "p: Y phosphorylates S at S1"), "fold")],
     [_rate_of("Phosphorylation", "k*subj_0", "k")], MechanismError,
     r"row 'u', a Conversion, builds no rule .*statement they build \(`Z increases Y`\)"),
    # A catalyst written on both sides reads as one written `by` it.
    ([(("a: K phosphorylates E at S1", "b: E{pS1} + S -> E{pS1} + P"), "fold")],
     [_rate_of("Phosphorylation+Conversion", "k", "k")], MechanismError,
     r"K, an input of it, is read nowhere: read it by its role \(`enz`\)"),
    # A rate reading a form its rows fold away.
    ([(("k: K phosphorylates M{pS5} at S1", "p: M{pS1} phosphorylates E at S1"), "fold")],
     [_rate_of("Phosphorylation", "k*enz_0*sub_0", "k")], MechanismError,
     r"reads `amount\(M\(S5='p'\)\)`, but nothing .* declare it present in `seeds`"),
    # A bare role two joined rows fill apart, named by position.
    ([(("r: RAF phosphorylates MEK at S218", "p: MEK{pS218} phosphorylates ERK at T185"), "fold")],
     [_rate_of("Phosphorylation", "k/(1+sub)", "k")], MechanismError,
     r"`sub` is ERK and MEK in the joined statements: write which, by its statement's position, "
     r"a list role's item first: `sub_0`, `sub_1`"),
    # A list role holding several, named by item, then by row.
    *[([(("a: E + S -> ES", "d: ES -> E + P"), "fold")], [_rate_of("Conversion", rate, "k")],
       MechanismError, match) for rate, match in [
        ("k*obj_from_0", r"reads `obj_from_0`, which holds 2 agents: read each by its item, then "
                         r"its statement's position: `obj_from_0_0`, `obj_from_1_0`$"),
        ("k*obj_from", r"`obj_from` is E and ES and S in the joined statements: write which, by "
                       r"its statement's position, a list role's item first: `obj_from_0_0`, "
                       r"`obj_from_1_0`, `obj_from_1`$")]],
    # Two rows INDRA builds rules of one name for, each read.
    *[([(rows + ("t: X{@nucleus} increases G",), "fold")],
       [_rate_of("IncreaseAmount", "k*agent_0", "k")], MechanismError,
       rf"{form}, an input of it, is read nowhere: read it by its role \(`agent_1`\)")
      for rows, form in [(("m: X{pS1} moves from cytoplasm to nucleus",
                           "n: X{-pS1} moves from cytoplasm to nucleus"), r"X\{-pS1\}"),
                         (("n: X{-pS1} moves from cytoplasm to nucleus",
                           "m: X{pS1} moves from cytoplasm to nucleus"), r"X\{pS1\}")]],
    # A feedback row acting as the form the last row's catalyst folds from.
    *[([(rows, "fold")], [_rate_of("Phosphorylation", rate, "k")], MechanismError,
       r"row 'b' folds .*: M is read nowhere")
      for rows, rate in [
        (("a: K phosphorylates M at S1", "b: M{pS1} inhibits K", "r: M{pS1} phosphorylates E at S2"),
         "k*enz_0"),
        (("a: K{-pS9} phosphorylates M at S1", "b: M{pS1} phosphorylates K at S9",
          "r: M{pS1} phosphorylates E at S2"), "k*sub_1"),
        (("b: M{pS1} phosphorylates K at S9", "a: K{-pS9} phosphorylates M at S1",
          "r: M{pS1} phosphorylates E at S2"), "k*sub_0")]],
    # What acts stands for no row making it as it acts.
    ([(("a: K phosphorylates M at S1", "b: M{pS1} inhibits K", "r: M{pS1} phosphorylates E at S2"),
       "fold")], [_rate_of("Phosphorylation", "k*sub_0", "k")], MechanismError,
     r"row 'a' folds .*: K, an input of it, is read nowhere"),
    # A complex's members alike in either order, one of them read.
    *[([(("b: A binds B binds C", "p: A{!B, !C} phosphorylates S at S1"), "fold"), (w, "indra_default")],
       [_rate_of("Phosphorylation", "k", "k")], MechanismError,
       "row 'b' .*A, an input of it, is read")
      for w in ("w: B binds C", "w: C binds B")],
    # A control row acting on the last row's product, or a step putting back
    # another's site only on the product, drives nothing.
    *[([(rows, "fold")], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)], **more)],
        MechanismError, rf"more of what rows \['{loose}'\]")
      for rows, stype, rate, more, loose in [
        (("x: X activates S{pS1}", "p: K phosphorylates S at S1"), "Phosphorylation",
         "k*enz_1*subj_0", {}, "x"),
        (("x: X activates C", "p: A -> C"), "Conversion", "k/(1+subj_0/K)", {}, "x"),
        (("x: X activates G", "s: T increases G"), "IncreaseAmount", "k/(1+subj_0/K)", {}, "x"),
        (("r0: U inhibits M", "r1: Q -> M by X"), "Conversion", "k*subj_1*subj_0",
         {}, "r0")]],
    # A move of the last row's catalyst its rate does not read; a cause a row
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
    ]],
    # A folded row taking away what the reaction has or goes through, not as it
    # does.
    (*_folded(("d: S -> P by J", "p: S -> P + Q by K"), "k*(1+subj_0/subj_1)"), MechanismError,
     r"by row 'd', its rows do another way, `S -> P`: one rate is not both"),
    # An input its rows hand on, or that nothing feeds, read nowhere.
    (*_folded(("m: MDM2 moves from cytoplasm to nucleus", "n: NUTLIN binds MDM2",
     "b: MDM2{@nucleus, ~NUTLIN} binds TP53", "t: TP53{~MDM2} increases CDKN1A"),
     "k*members_0_1/(1+members_1_2/K)"), MechanismError, r"MDM2, an input of it"),
    (*_folded(("m: NFAT moves from cytoplasm to nucleus", "n: YWHA binds NFAT",
     "t: NFAT{@nucleus, ~YWHA} increases IL2"), "k/(1+members_0_1/K)"), MechanismError,
     r"NFAT, an input of it"),
    (*_folded(("a: E + S -> ES", "d: ES -> E + P", "p: P phosphorylates M at S2"), "k"),
     MechanismError, r"an input of it"),
    # A homodimer's molecule, as the reaction takes it and as it makes it.
    (*_folded(("b: S binds S", "r: K phosphorylates S{~S} at S1"), "k*members_0_0"),
     MechanismError,
     r"reads S, which counts both the S\{-pS1, ~S\} its reaction takes and the S\{pS1, ~S\} it"),
    # One claim written twice.
    (*_folded(("a: A -> B", "b: A becomes B"), "k*obj_from_0"), MechanismError,
     r"are one statement"),
    # P{pS1} acts bound to the other P, which is the input: the binding turns neither's state.
    (*_folded(("b: P{pS1} binds P", "p: P{pS1, !P} phosphorylates S at S2"), "k"),
     MechanismError, r"`members_1_0`"),
    # An input of a step, read nowhere, a control row acting on it or not.
    *[(*_folded(rows, law, policy=policy), MechanismError, match) for rows, law, policy, match in [
        (("a: E + S{-pS1} -> ES", "d: ES -> E + S{pS1}", "p: S{pS1} phosphorylates M at S2"),
         "k", "fold", "an input of it"),
        # A step's catalyst driven by what the steps make, by a row nothing reads.
        *[(rows, "k", "fold", match) for rows, match in [
            (("y: S activates E", "a: P -> S by E{activity:on}", "d: S becomes K"),
             "row 'y' .*P is read nowhere"),
            (("y: S phosphorylates E at S1", "a: P -> S by E{pS1}", "d: S becomes K"),
             "row 'y' .*P is read nowhere")]],
        # What makes the molecule already turned is a second way, from another, in any order; from
        # nothing, an input.
        *[(rows, "k", "fold", match) for a, b, c, match in [
            ("a: Y phosphorylates X at S5", "b: Z becomes X{pS5}", "c: X{pS5} becomes L",
             "by row '[ab]', its rows do another way"),
            ("a: X moves from cytoplasm to nucleus", "b: T increases X{@nucleus}",
             "c: K phosphorylates X{@nucleus} at S1", "row 'b' .*T, an input of it, is read nowhere"
             )] for rows in [(a, b, c), (b, a, c)]],
        (("x: A{-pS1} inhibits E", "r: A{-pS1} -> A{pS1} by E"), "k*(1+subj_0)/(1+obj_to_1)^3",
         "fold", r"rises as A\{-pS1\} rises"),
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
    # What a second source makes or uses up beside the reaction.
    *[(*_folded(rows, law, policy=policy, apart=[(apart, "indra_default")]), MechanismError, match)
      for rows, law, policy, apart, match in [
        (("a: T becomes L", "c: L is produced"), "k*source_0", "fold", "q: U increases T",
         r"by row 'a', its rows do another way, `T -> L`"),
        (("x: L activates K", "p: K phosphorylates S{!L} at S1"), "k/(1+subj_0)", "fold",
         "b: L binds S", "falls as L rises"),
      ]],
    # A step's molecule in both roles, a molecule made where the chain does not
    # place it, the last row's catalyst taken by its steps, a read moving against its row, and an
    # input in the reaction read so it moves nothing.
    *[(*_folded(rows, law, apart=apart), MechanismError, match)
      for rows, law, apart, match in [
        (("a: A moves from cytoplasm to nucleus",
          "b: A{@nucleus} phosphorylates A{@cytoplasm} at S1", "z: D phosphorylates A{pS1} at T2"),
         "k", [],
         r"A, an input of it, is read nowhere: .* or A\{@cytoplasm\} by its "),
        (("a: J increases P{@nucleus}", "z: S -> P by K"), "k*(1+subj_0)",
         [("c: P{@cytoplasm} phosphorylates Q at S1", "indra_default")],
         r"row 'z' makes P with its location unwritten, so in the cytoplasm"),
        (("x: S{pS5, -pS1} inhibits K", "p: K phosphorylates S at S1"),
         "k*enz_1*(subj_0**2 - (subj_0 - 1)*(subj_0 + 1))",
         [("q: Q phosphorylates S at S5", "indra_default")],
         r"S\{pS5, -pS1\} lowers its reaction, but the net rate .* does not change with it"),
      ]],
    # A molecule named as a parameter its binding mints.
    (*_folded(("x: D inhibits K", "p: K phosphorylates x_p_k at S1"), "k*enz/(1+subj_0)"),
     ModelUpdateError, r"`x_p_k` names two components of the model"),
    # A catalyst the composite takes or makes; a step making a catalyst others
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
     ModelUpdateError, r"takes `S\{pS1\}`, which nothing forms but row 'a', of what the reaction "
     "makes: seed it"),
    # A partner left unwritten; a control row folded beside what it turns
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
         ModelUpdateError, r"takes `KRAS\{gtpbound:on\}`, which nothing forms but row 's'"),
        (("x: CAMP activates PKA", "i: PKI inhibits PKA"), "k*subj_0", "fold", [],
         ModelUpdateError, r"takes `PKA\{activity:on\}`, which nothing forms but row 'x'"),
        (("c: S -> M by E{pS1}", "x: M + E{-pS1} -> ME"), "k*subj_0", "fold", [], MechanismError,
         r"its rate reads `amount\(E\(S1='p'\)\)`, but nothing in the model forms it"),
      ]],
    # A form the scheme takes that nothing forms, or that its own rows fold away.
    *[(*_folded(rows, law), ModelUpdateError, match) for rows, law, match in [
        (("a: D binds D", "z: D{!D} -> D + D"), "k",
         r"takes `D\{!D\}`, which nothing forms but row 'a', of what the reaction makes"),
        (("a: A -> B", "p: S{pS5} + S + B -> D"), "k",
         r"takes `S\{pS5\}`, which nothing forms: seed it"),
        (("b: S{pT5} -> S{pS1, -pT5} by K", "c: L phosphorylates S{pS1} at T5"), "k*subj",
         r"takes `S\{pT5, -pS1\}`, which nothing forms: seed it, or in its scheme"),
        (("a: PP2A dephosphorylates NFAT at S1", "b: CN dephosphorylates NFAT{-pS1} at S5"),
         "k*enz_0", r"takes `NFAT\{pS1, pS5\}`, which nothing forms: seed it\."),
        (("b: L dephosphorylates A{pT5} at S1", "c: A{-pS1, pT5} -> W"), "k*enz",
         r"takes `A\{pT5, pS1\}`, which nothing forms: seed it"),
      ]],
    # Ways back by state, advice from the rows.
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
    # A way through changing nothing beside one that does (an unspelt row
    # taking back what the reaction makes; one turning the start form); a trimer; a row making
    # what the reaction makes, beside it, with no subject; a row taking the reaction's product;
    # a last row turning nothing its rows give it; a row making in one form what the last takes
    # in another; rows taking a molecule in a state and in none.
    *[(*_folded(rows, law), MechanismError, match) for rows, law, match in [
        (("b: A binds B binds C", "p: K phosphorylates A{!B, !C} at S1"), "k",
         r"B, an input of it, is read nowhere: .*\(`members_1_0`\), or C by its"),
        (("j: P is produced", "p: S -> P by K"), "k",
         r"nothing in common with row 'j' but what it makes"),
        (("a: DHAP -> G3P by TPI", "z: F16BP -> DHAP + G3P by ALDO"), "k",
         r"by row 'a', its rows do another way, `DHAP -> G3P`"),
        (("k: K phosphorylates R at Y1", "c: R{pY1} -> R{pY1, @endosome} by DNM"), "k*enz_0",
         r"writes loc of R on one side only"),
        (("g: OAA + GLU -> ASP + AKG by GOT2",
          "t: ASP{@mitochondria} -> ASP{@cytoplasm} by SLC25A12"), "k",
         r"by row 'g', its rows do another way, `OAA \+ GLU -> ASP\{@cytoplasm\} \+ AKG`"),
    ]],
    # A scheme writing what no row writes; one reading listed once.
    *[([(rows, "fold")], [_scheme(stype, scheme, "k", policy="fold")], MechanismError, match)
      for rows, stype, scheme, match in [
        (("a: K phosphorylates S at S1", "z: J phosphorylates S{pS1} at S2"), "Phosphorylation",
         "sub_1(mod_0='on', mod_1='off') >> sub_1(mod_0='on', mod_1='on') @ k*amount(enz_0)",
         r"takes `S\{pS1\}`, which row 'a' makes: write that row a step of it"),
        (("b: Y binds S", "c: X activates S{!Y}", "p: S{activity:on} -> P"), "Conversion",
         "subj() >> obj_to() @ k", r"the nearest they come is `S\{activity:on, ~Y\} -> P`$")]],
    # A move leaving unwritten where it makes its product.
    (*_folded(("x: INS activates GLUT1", "t: GLC{@extracellular} -> GLC by GLUT1{activity:on}"),
              "k*subj_0"), MechanismError,
     r"turns `GLC\{@extracellular\}` into `GLC`, leaving unwritten where it makes it"),
    # A dimer's dissociation feeding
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
         [], r"more of what rows \['a'\]"),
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
        # A way back feeds nothing, so what the row it turns back converts on is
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
           r"row 'b' folds into its rate .*: B is read nowhere")
          for step, s in (("Z -> S by B", "S"), ("S{-pS1} -> S{pS1} by B", "S{pS1}"))),
        # An input no path leads on from does not stand for one it does.
        (("a: C{-pS1} -> A", "b: K dephosphorylates C at S1", "c: P phosphorylates C at S1"),
         "k*obj_from", [], r"row 'b' .*: K, an input of it, is read nowhere"),
        (("a: C + D{-pS1} -> A", "b: K dephosphorylates D at S1", "c: K phosphorylates D at S1"),
         "k*obj_from_1_0", [], r"row 'a' .*: C, an input of it, is read nowhere"),
        (("a: B -> A by A", "b: A{pS1} -> D by K"), "k*subj_1", [],
         r"more of what rows \['a'\]"),
        # Rows feeding only each other.
        (("a: K -> B", "b: B -> E + K{pS1}", "c: E phosphorylates A at S1"), "k", [],
         r"row 'a' folds into its rate .*: K, an input of it, is read nowhere"),
      ]],
])
def test_a_chain_is_refused(rows, definitions, error, match):
    with pytest.raises(error, match=match):
        _build(rows, *definitions)


@pytest.mark.parametrize("amount", ["x_p_rate", "x_p_rate*2", "x_p_inhibited_by_0"])
def test_a_seed_reading_a_rate_is_refused(amount):
    """LibSBML's circular dependency, the seed reading the rate over its own
    species; One reading an amount the rate reads became a fitted constant."""
    rows, definitions = _folded(("x: D inhibits K", "p: K phosphorylates S at S1"),
                                "k*enz/(1+subj_0)")
    read = amount.split("*")[0]
    with pytest.raises(ModelUpdateError, match=rf"seed 'S' starts at .* reads `{read}`"):
        _build(rows, *definitions, seeds=[("S", Agent("S"), amount)])


def test_a_seed_of_a_complex_may_take_a_members_name():
    """Seed 'X' of K{!X} was refused for an `X_init` clash, though X, which it
    declares, gets no seed of its own."""
    seed = Agent("K", bound_conditions=[BoundCondition(Agent("X"))])
    _build([("b: X binds K", "indra_default"), ("p: K phosphorylates S at S1", "indra_default")],
           seeds=[("X", seed, 1.0)])


def test_a_row_minting_a_molecules_seed_is_told_to_rename_the_row():
    """It was told to rename the molecule, which named nothing twice."""
    definition = {"statement_type": "Phosphorylation", "policy": "w", "parameters": ["init"],
                  "scheme": "enz() + sub(mod='off') >> enz() + sub(mod='on') @ init"}
    with pytest.raises(ModelUpdateError, match=r"`S_init`, the seed the server gives molecule S, "
                                               r"is a constant .* rename the row or its parameter"):
        _build([("S: K phosphorylates S at S1", "w")], definition)


@pytest.mark.parametrize("row", ["a: A{pS1} becomes A{pT2}", "a: A{pS1} -> A{pT2}"])
def test_a_row_turning_a_molecule_into_itself_half_written_is_refused(row):
    """Alone, the rule making A{pT2} new without S1 failed in BioNetGen."""
    with pytest.raises(MechanismError, match=r"row 'a' turns `A\{pS1\}` into `A\{pT2\}`"):
        _built([("q: K phosphorylates A at S1", "indra_default"), (row, "mass_action")])


@pytest.mark.parametrize("row, rule", [
    ("d: A{!B} -> A + B", "A(b=1) % B(a=1) >> A(b=None) + B(a=None)"),
    ("d: A{!B} -> X + B", "A(b=1) % B(a=1) >> X() + B(a=None)"),
])
def test_a_conversion_making_a_partner_it_takes_lets_go_of_it(row, rule):
    """B, carried out of the complex with its bond unwritten, failed in
    BioNetGen as a molecule made new without its site."""
    from petab_mcp import notation

    rows = ["b: A binds B", row]
    stmts = stmts_from_json([with_defaults(notation.parse(r)["statement"]) for r in rows])
    model, (_, emission) = assemble(
        [(stmts[0], "indra_default", "b"), (stmts[1], "mass_action", "d")], {}, dict(M.REGISTRY))
    assert [str(model.rules[r].rule_expression) for r in emission.rules] == [rule]
    _built([("b: A binds B", "indra_default"), (row, "mass_action")])


def test_a_conversion_letting_go_of_a_partner_takes_no_product_away():
    """A and B, its products, matched inside the complex it takes, so its own
    reaction was named a step taking the product away."""
    end = _end(_build([(("a: K phosphorylates E at S1", "z: A{!B} -> A + B by E{pS1}"), "fold"),
                       ("q: A binds B", "indra_default")],
                      _rate_of("Phosphorylation+Conversion", "k*enz_0", "k")))
    assert "consumes" not in end.rate and _kinds(end) == {"activated_by": ["K"]}


def test_a_seed_places_no_molecule_a_row_makes():
    """A seed of P in the endosome, where no row places it, moved where z makes
    P, so nothing formed the P{@nucleus} q reads."""
    _built([("z: S -> P by K", "indra_default"),
            ("q: P{@nucleus} phosphorylates Q at S1", "indra_default")],
           seeds=[("P_endosome", Agent("P", location="endosome"), 1.0)])


def test_a_molecule_named_as_a_late_seed_is_refused():
    """B, made by one way of a `|` line, is seeded after the first check, and
    PySB's duplicate `B_init` escaped as a failed expansion."""
    iso = {"statement_type": "Conversion", "policy": "iso",
           "scheme": "obj_from() | obj_to() @ kon, koff", "parameters": ["kon", "koff"]}
    with pytest.raises(ModelUpdateError, match=r"`B_init` names two components .*`<molecule>_init`"):
        _build([("c: A -> B", "iso"), ("q: K phosphorylates B_init at S1", "indra_default")], iso)


def test_a_seed_named_as_a_parameter_a_row_mints_is_refused():
    """Seed `x_p` starts at `x_p_init`, the `init` binding x+p mints, and PySB's
    duplicate escaped `make_changes`."""
    with pytest.raises(ModelUpdateError, match=r"seed 'x_p' starts at `x_p_init`, which a row "):
        _build([(("x: D inhibits K", "p: K phosphorylates S at S1"), "fold")],
               _rate_of("Phosphorylation", "init/(1+subj_0)", "init"),
               seeds=[("x_p", Agent("S"), 1.0)])


def test_a_seed_named_as_a_molecule_is_refused_as_that():
    """Seed `B` beside molecule `B_init` was told a row mints `B_init`."""
    with pytest.raises(ModelUpdateError, match=r"seed 'B' starts at `B_init`, the name of a "
                                               r"molecule a row names: name the seed apart"):
        _build([("q: K phosphorylates B_init at S1", "indra_default")],
               seeds=[("B", Agent("B"), 1.0)])


@pytest.mark.parametrize("rows, law, seed, implied", [
    # PTEN's conversion back beside PI3K's, as its phosphatase is; a mutant
    # taken and given back by the steps, made new as it was.
    (("q: PIP3 -> PIP2 by PTEN", "p: PIP2 -> PIP3 by PI3K"), "k/(1+subj_0/K)", "PIP2",
     {"inhibited_by": ["PTEN"]}),
    (("a: R{mut:V600E} -> RI", "b: RI -> R + L"), "k", "R{mut:V600E}", {}),
    # A row putting back what the last row makes keeps the state the last row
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
    *[(rows, [definition], {"implied": implied}) for rows,definition,implied in [
            # Two kinases of one site each raise it.
            ([(("a: RAF phosphorylates MEK at S218", "b: BRAF phosphorylates MEK at S218",
                "p: MEK{pS218} phosphorylates ERK at T185"), "fold")],
             _rate_of("Phosphorylation", "k*enz_0+k2*enz_1", "k", "k2"),
             {"activated_by": ["RAF", "BRAF"]}),
            # A control subject the reaction takes in a sub-form: signed by its coefficient.
            ([(("x: S{pS1, -pS2} inhibits K", "r: K phosphorylates S at S2"), "fold"),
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
    *[([rows, *_FOXO] if "FOXO" in str(rows) else [rows], [definition], {"implied": kinds}) for rows,definition,kinds in [
            # What a move moves carries it to the row acting where it went.
            ((("m: TF moves from cytoplasm to nucleus", "t: TF{@nucleus} increases G"), "fold"),
             _rate_of("IncreaseAmount", "k*agent_0", "k"), {"activated_by": ["TF"]}),
        ]],
    *[(rows, [definition], {} if kinds is None else {"implied": kinds}) for rows,definition,kinds in [
            # A row's bond held where the scheme writes its molecule in a complex with another.
            ([("r1: EGF binds EGFR", "indra_default"), ("r2: GRB2 binds EGFR{!EGF}", "written")],
             _scheme("Complex", "members_0(members_1=None) + members_1(members_0=None) | "
                     "members_0(members_1=1) % members_1(members_0=1) @ kf, kr", "kf", "kr"), None),
        ]],
    *[(rows, [definition], {"derived": derived, "ways": ways}) for rows,definition,derived,ways in [
            # Cetuximab blocking EGF's activation of EGFR: an input of that activation.
            ([(("x: CETUXIMAB inhibits EGFR", "a: EGF activates EGFR"), "fold")],
             _rate_of("Activation", "k*subj_1/(1+subj_0/K)", "k", "K"), {}, {}),
            ([(("x: CETUXIMAB inhibits EGFR", "a: EGF activates EGFR"), "fold")],
             _rate_of("Activation", "k*subj_1*subj_0", "k"), {"inhibited_by_0": "activated_by"}, {}),
        ]],
    *[(rows, [definition], {"implied": implied, "derived": derived, "ways": ways})
      for rows, definition, implied, derived, ways in [
            # A GEF before a GAP undoes the GAP's turn: it lowers it.
            ([(("x: SOS1 is a GEF for KRAS", "g: NF1 is a GAP for KRAS"), "fold"),
              ("z: SOS2 is a GEF for KRAS", "indra_default")], _rate_of("Gap", "k*gap_1*gef_0", "k"),
             {"inhibited_by": ["SOS1"], "activated_by": ["NF1"]},
             {"inhibited_by_0": "activated_by"}, {}),
        ]],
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
    *[(rows, [definition], {"implied": implied, "derived": derived})
      for rows, definition, implied, derived in [
            # A link driving no way is no way of its row: EGF drives SHC's phosphorylation through
            # the receptor's autophosphorylation, though that row writes EGFR unbound to EGF.
            ([(("b: EGF binds EGFR", "t: EGFR{!EGF} autophosphorylates at Y1068",
                "p: EGFR{pY1068} phosphorylates SHC at Y317"), "fold")],
             _rate_of("Phosphorylation", "k*members_0_0/(K+members_0_0)", "k", "K"),
             {"activated_by": ["EGF"]}, {}),
            # Putting back the K{activity:on} the row spends uses up the K{activity:off} it makes.
            ([(("x: X activates K", "r: K{activity:on} + C{activity:off} -> K{activity:off} + "
                "C{activity:on}"), "fold"), ("z: L activates K", "indra_default")],
             _rate_of("Conversion", "k/(1+subj_0)", "k"),
             {"inhibited_by": ["X"]}, {}),
        ]],
    # A phosphatase undoing a removal chain's step lowers it.
    ([(("k: K phosphorylates S at S1", "p: P dephosphorylates S at S1", "d: S{pS1} is degraded"),
       "fold")], [_rate_of("DecreaseAmount", "k*enz_0/(1+enz_1)", "k")],
     {"implied": {"activated_by": ["K"], "inhibited_by": ["P"]}}),
    # A phosphatase undoing the last row is no product feedback on a rate.
    ([(("d: DUSP6 dephosphorylates ERK at T185", "m: MEK phosphorylates ERK at T185"), "fold")],
     [_rate_of("Phosphorylation", "k*enz_1/(1+enz_0/K)", "k", "K")],
     {"implied": {"inhibited_by": ["DUSP6"], "activated_by": ["MEK"]}}),
    # A folded row undoing another folds nothing away: USP7 read on MDM2's
    # step beside P53's synthesis.
    ([(("u: MDM2 ubiquitinates P53 at K48", "b: USP7 deubiquitinates P53 at K48",
        "d: P53{ubK48} is degraded"), "fold"), ("l: P53 is produced", "indra_default")],
     [_rate_of("DecreaseAmount", "k*enz_0/(1+enz_1)", "k")],
     {"implied": {"activated_by": ["MDM2"], "inhibited_by": ["USP7"]}}),
    # A catalyst turns nothing: X acts on C's turn alone.
    ([(("x: X inhibits C", "r: C{activity:off} -> C{activity:on} by K{activity:on}"), "fold"),
      ("z: L activates K", "indra_default")],
     [_rate_of("Conversion", "k*subj_1/(1+subj_0)", "k")],
     {"implied": {"inhibited_by": ["X"], "activated_by": ["K"]}, "derived": {}}),
    # A bridge between two others: too much of either keeps the K that q acts by from the other.
    ([(("b: X binds K binds Y", "q: K{!X, !Y} phosphorylates S at S1",
        "p: K{!X, ~Y} phosphorylates S{pS1} at S2"), "fold")],
     [_rate_of("Phosphorylation", "k*members_0_0*members_2_0", "k")],
     {"implied": {"modulated_by": ["X", "Y"]},
      "derived": {"modulated_by_0": "activated_by", "modulated_by_1": "activated_by"}}),
    # A dimer of liganded receptors, expanded with two of the receptor.
    *[(rows, [definition], {"implied": implied}) for rows, definition, implied in [
        ([(("l: EGF binds EGFR{!EGFR}", "t: EGFR{!EGF, !EGFR} autophosphorylates at Y1068"),
           "fold"),
          ("d: EGFR binds EGFR", "indra_default")],
         _rate_of("Autophosphorylation", "k*members_0_0", "k"), {"activated_by": ["EGF"]}),
        ([(("b: EGF binds EGFR", "d: EGFR{!EGF} binds EGFR{!EGF}",
            "p: EGFR{!EGFR} phosphorylates SHC at Y317"), "fold")],
         _rate_of("Phosphorylation", "k*members_0_0", "k"), {"activated_by": ["EGF"]}),
        ([(("j: JAK phosphorylates STAT at Y701", "d: STAT{pY701} binds STAT{pY701}",
            "t: STAT{!STAT} increases IRF1"), "fold")],
         _rate_of("IncreaseAmount", "k*enz_0", "k"), {"activated_by": ["JAK"]}),
        # A folded four-member binding, each partner read, too much of one keeping the rest apart.
        ([(("b: A binds B binds C binds D", "p: A{!B, !C, !D} phosphorylates S at S1"), "fold")],
         _rate_of("Phosphorylation", "k*members_1_0*members_2_0*members_3_0", "k"),
         {"modulated_by": ["B", "C", "D"]}),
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
         _rate_of("IncreaseAmount", "k*sub_0/(1+enz_0/K)", "k", "K"),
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
    # A phosphatase beside its kinase lowers it; a site turned both ways read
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
    # Written in another order, as in the first: a cascade, a feedback loop, a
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
          "t: FOXO{@nucleus} increases G"), "IncreaseAmount", "k*sub_1/(1+enz_1/K)",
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
              "m: NFKB{~IKB} moves from cytoplasm to nucleus"), "k*enz_0*members_1_1/(1+sub_0)",
             ["IKK", "NFKB"]),
            (("m: NFKB{~IKB} moves from cytoplasm to nucleus", "b: IKB{-pS32} binds NFKB",
              "i: IKK phosphorylates IKB at S32"), "k*enz_2*members_1_1/(1+sub_2)",
             ["NFKB", "IKK"])]],
        (("l: EGF binds EGFR", "d: EGFR{!EGF} binds EGFR{!EGF}",
          "t: EGFR{!EGFR} autophosphorylates at Y1068", "z: EGFR{pY1068} phosphorylates SHC at Y317"),
         "Phosphorylation", "k*members_0_0", {"activated_by": ["EGF"]}),
    ]],
    # In either order alike; a conversion strips what it makes as a
    # phosphorylation does; a kinase feeding its phosphatase lowers nothing; an inhibitor's object
    # form and an activator's kept.
    *[([(rows, "fold"), *apart], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)])],
       {"implied": implied}) for rows, apart, stype, rate, implied in [
        *[(pre + (last,), [], stype, rate.format(**{r[0]: i for i, r in enumerate(pre)}), implied)
          for pre0, last, stype, rate, implied in [
              (("c: A -> M{-pS1}", "k: K phosphorylates M at S1"), "d: M{pS1} is degraded",
               "DecreaseAmount", "k*enz_{k}", {"activated_by": ["K"]}),
              (("s: A -> B{-pS1}", "u: K phosphorylates B at S1"), "d: B{pS1} -> C", "Conversion",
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
        (("t: T increases M{-pS1}", "d: M is degraded", "k: K phosphorylates M at S1",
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
    # A molecule made new where a row states it, a catalyst made new in a
    # state, 14-3-3 holding YAP1{pS127} away from the YAP1 asked free of it (LATS1, marking YAP1
    # that moves as fast marked, both ways).
    *[([(rows, "fold")], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)], **more)],
       {"implied": implied}) for rows, stype, rate, more, implied in [
        *[(rows, "IncreaseAmount", rate, {}, {"activated_by": ["TF"]}) for rows, rate in [
            (("t: TF increases MRNA{@nucleus}", "e: MRNA{@nucleus} moves from nucleus to cytoplasm",
              "z: MRNA is degraded", "l: MRNA{@cytoplasm} increases PROT"), "k*subj_0"),
            (("e: MRNA{@nucleus} moves from nucleus to cytoplasm", "t: TF increases MRNA{@nucleus}",
              "z: MRNA is degraded", "l: MRNA{@cytoplasm} increases PROT"), "k*subj_1")]],
        (("c: PROCASP3 -> CASP3{activity:on} by CASP8", "p: PARP -> CPARP by CASP3{activity:on}"),
         "Conversion", "k*subj_0", {}, {"activated_by": ["CASP8"]}),
        # A folded catalyst read as its making rows take it, as read in turn: primed, moved.
        (("a: A phosphorylates M{@cytoplasm} at S5", "v: M{pS5} moves from cytoplasm to nucleus",
          "k: K phosphorylates M{pS5, @nucleus} at S1", "p: M{pS1} phosphorylates E at S1"),
         "Phosphorylation", "k*enz_0*enz_2", {}, {"activated_by": ["A", "K"]}),
        (("a: LATS1 phosphorylates YAP1 at S127", "y: YWHAB binds YAP1{pS127}",
          "m: YAP1{~YWHAB} moves from cytoplasm to nucleus"), "Translocation",
         "k/(1+enz_0/K)/(1+members_0_1/K)", {},
         {"modulated_by": ["LATS1"], "inhibited_by": ["YWHAB"]}),
    ]],
    # rounds twenty-six and twenty-seven: a second source of the last row's product raises it.
    *[([(rows, "fold"), *apart], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)])],
       {"implied": implied}) for rows, apart, stype, rate, implied in [
        (("j: J phosphorylates S at S1", "p: K phosphorylates S at S1"), [], "Phosphorylation",
         "k*enz_1*enz_0", {"activated_by": ["J", "K"]}),
        (("x: X inhibits EGFR", "a: EGF inhibits EGFR"), [("l: L activates EGFR", "indra_default")],
         "Inhibition", "k*subj_1*(1+subj_0/K)", {"activated_by": ["X", "EGF"]}),
        (("y: Y activates S", "x: X activates S"), [], "Activation", "k*subj_1*subj_0",
         {"activated_by": ["Y", "X"]}),
        (("h: H is a GEF for RAS", "s: SOS is a GEF for RAS"), [], "Gef", "k*gef_1*gef_0",
         {"activated_by": ["H", "SOS"]}),
    ]],
    # A second producer, a degrader competing with a conversion, a phosphatase
    # of the last row's site, a drug holding the target the next row asks free of it, a folded
    # catalyst in the state it starts in, and a row driving the last both ways, directly and by a
    # path.
    *[([(rows, "fold")], [_rate_of(stype, rate, *("k", "K")[:1 + ("K" in rate)])],
       {"implied": implied, "derived": derived})
      for rows, stype, rate, implied, derived in [
        (("c: CTNNB1 increases MYC", "u: STAT3 increases MYC"), "IncreaseAmount", "k*subj_0",
         {"activated_by": ["CTNNB1"]}, {}),
        (("d: D decreases A", "c: A -> K", "z: A is produced", "r: K phosphorylates E at S1"),
         "Phosphorylation", "k/(1+subj_0)", {"inhibited_by": ["D"]}, {}),
        (("d: PP2A dephosphorylates ERK at T185", "a: SRC phosphorylates ERK at Y187",
          "m: MEK phosphorylates ERK{pY187} at T185"), "Phosphorylation", "k*enz_1/(1+enz_0/K)",
         {"inhibited_by": ["PP2A"], "activated_by": ["SRC"]}, {}),
        (("s: SORAFENIB binds RAF", "r: RAF{~SORAFENIB} phosphorylates MEK at S218",
          "p: MEK{pS218} phosphorylates ERK at T185"), "Phosphorylation",
         "k*members_1_0/(1+members_0_0/K)",
         {"inhibited_by": ["SORAFENIB"], "activated_by": ["RAF"]}, {}),
        (("b: P16 binds CDK4", "c: CYCD + CDK4{~P16} -> CYCDCDK4", "z: CDK4 is produced",
          "p: CYCDCDK4 phosphorylates RB at S780"), "Phosphorylation",
         "k*obj_from_0_1/(1+members_0_0/K)",
         {"inhibited_by": ["P16"], "activated_by": ["CYCD"]}, {}),
        (("k: K phosphorylates X at S5", "q: X{pS5, @nucleus} phosphorylates M at S1",
          "p: M{pS1} phosphorylates A at S1"), "Phosphorylation", "k*enz_0",
         {"activated_by": ["K"]}, {}),
    ]],
    # Second sources, and a loss of what the reaction does not have.
    (*_folded(("a: GLC + ATP -> G6P + ADP by HK1", "b: GLC -> G6P by HK2"), "k*(subj_0+subj_1)"),
     {"implied": {"activated_by": ["HK1", "HK2"]}}),
    (*_folded(("a: GLC -> G6P by HK1", "b: GLC -> G6P by HK2"), "k*(subj_0+subj_1)"),
     {"implied": {"activated_by": ["HK1", "HK2"]}}),
    (*_folded(("a: T decreases M", "b: U decreases M"), "k*(subj_0+subj_1)"),
     {"implied": {"activated_by": ["T", "U"]}}),
    (*_folded(("i: IKK phosphorylates IKB at S32", "d: IKB{pS32} is degraded", "b: IKB binds NFKB",
     "m: NFKB{~IKB} moves from cytoplasm to nucleus", "z: IKB{-pS32} is produced"), "k*enz_0"),
     {"implied": {"activated_by": ["IKK"]}}),
    # An input handed on by a row acting as a form of it, a location written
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
     "m: NFKB{~IKB} moves from cytoplasm to nucleus", "z: IKB is produced"), "k*(1+subj_1)"),
     {"implied": {"activated_by": ["IKK"]}}),
    (*_folded(('a: RAS{@"plasma membrane"} phosphorylates RAF at S1',
     "p: RAF{pS1} phosphorylates MEK at S1"), "k*enz_0"), {"implied": {"activated_by": ["RAS"]}}),
    # An input driving both ways; an active form made new.
    (*_folded(("b: D phosphorylates S at S1", "a: D binds K", "p: K{~D} phosphorylates S at S1"),
     "k*enz_0"), {"implied": {"modulated_by": ["D"]}}),
    (*_folded(("c: PROCASP3 -> CASP3 by CASP8", "x: XIAP inhibits CASP3",
     "z: PARP -> CPARP by CASP3"), "k*subj_0/(1+subj_1/K)"),
     {"implied": {"activated_by": ["CASP8"], "inhibited_by": ["XIAP"]}}),
    # A read of the last row's own product; a complex given back changed; steps
    # in any order.
    (*_folded(("a: A -> B", "c: B -> C"), "k/(1+obj_to_0_1/K)"), {}),
    (*_folded(("a: E + S{-pS1} -> ES", "d: ES -> E + S{pS1}"), "k"), {}),
    (*_folded(("a: A becomes S", "b: L phosphorylates S at S5",
               "c: S{pS5} is phosphorylated at T2"),
     "k"), {}),
    # What the rows feed on, what a binding acts on and a catalyst folded away
    # are no inputs to be read, but signed where a rate reads them.
    (*_folded(("a: A + Y -> B by U", "p: B phosphorylates S at S1"),
     "k*subj_0*obj_from_0_0/(1+obj_from_1_0)"),
     {"implied": {"activated_by": ["U", "A", "Y"]}, "derived": {"activated_by_2": "inhibited_by"}}),
    (*_folded(("b: D binds RAF", "p: RAF{~D} phosphorylates S at S1"),
     "k/(1+members_1_0)/(1+members_0_0)"), {"implied": {"inhibited_by": ["D"],
     "activated_by": ["RAF"]}, "derived": {"activated_by_0": "inhibited_by"}}),
    # An input of three rows is signed by all: S turns K off as fast as J on, which turns K on.
    (*_folded(("x: S{-pS1} inhibits K", "y: S{-pS1} activates J", "z: J activates K",
               "p: K phosphorylates S at S1"), "k/(1+subj_0)*(1+obj_1)"),
     {"implied": {"activated_by": ["J"]}, "derived": {}, "ways": {"S{-pS1}": -1}}),
    # X reaches the last row through a phosphatase, by the phosphatase's direct effect.
    (*_folded(("x: X activates P", "d: P dephosphorylates S at S1", "p: K phosphorylates S at S1"),
     "k/(1+subj_0*enz_1)"), {"implied": {"inhibited_by": ["X", "P"]}, "derived": {}}),
    # Two steps as near the last row compose in the order they feed, whichever is joined first.
    (*_folded(("b: L phosphorylates S at S5", "a: A becomes S",
               "c: S{pS5} is phosphorylated at T2"),
     "k*enz"), {"implied": {"activated_by": ["L"]}, "derived": {}}),
    # What a binding acts on, in the reaction: its own read claims nothing.
    (*_folded(("b: IKB binds NFKB{@cytoplasm}", "m: NFKB{~IKB} moves from cytoplasm to nucleus"),
     "k*(1+members_1_0/K)/(1+members_0_0/K)"), {"implied": {"inhibited_by": ["IKB"]},
     "derived": {}, "ways": {}}),
    # A phosphatase beside its kinase before the unphosphorylated form.
    *[(*_folded(rows, law), {"implied": {"inhibited_by": ["LATS1"], "activated_by": ["PP1"]},
                             "derived": {}})
      for g, p, m in [("g: LATS1 phosphorylates YAP1 at S127", "p: PP1 dephosphorylates YAP1 at S127",
                       "m: YAP1{-pS127} moves from cytoplasm to nucleus")]
      for rows, law in [((g, p, m), "k*enz_1/(1+enz_0/K)"), ((p, g, m), "k*enz_0/(1+enz_1/K)")]],
    # YWHA keeps FOXO out of the nucleus a row later too; AKT, marking FOXO that moves and acts as
    # fast marked, may do either.
    (*_folded(("a: AKT phosphorylates FOXO at T24", "b: YWHA binds FOXO{pT24}",
               "m: FOXO{~YWHA} moves from cytoplasm to nucleus", "t: FOXO{@nucleus} increases BIM"),
              "k*agent/(1+enz_0/K)/(1+members_0_1/K)"),
     {"implied": {"modulated_by": ["AKT", "YWHA"], "activated_by": ["FOXO"]},
      "derived": {"modulated_by_0": "inhibited_by", "modulated_by_1": "inhibited_by"}}),
    # An enzyme taken and given back over two steps, read.
    (*_folded(("a: E + S -> ES", "d: ES -> E + P", "p: P phosphorylates M at S2"),
              "k*obj_from_0_0*obj_from_1_0"), {"implied": {"activated_by": ["E", "S"]}}),
    (*_folded(("a: E + S{-pS1} -> ES", "d: ES -> E + S{pS1}", "p: S{pS1} phosphorylates M at S2"),
              "k*obj_from_0_0*obj_from_1_0"), {"implied": {"activated_by": ["E", "S"]}}),
    # An intermediate steps up, or the catalyst under a folded row's role, signed as
    # its rows are.
    *[(*_folded(rows, law, policy=policy), {"implied": implied, "derived": derived})
      for rows, law, policy, implied, derived in [
        *[(("m: M phosphorylates K at S9", "p: K{-pS9} phosphorylates S at S1"), law, "fold",
           {"inhibited_by": ["M"], "activated_by": ["K"]}, derived) for law, derived in [
               ("k/(1+enz_0)/(1+sub_0)", {"activated_by_0": "inhibited_by"}),
               ("k/(1+enz_0)*(1+sub_0)", {})]],
        # An input that feeds a conversion too, by both its rows; two inputs a bond tells apart.
        (("x: A activates K", "a: A -> B by U", "i: B inhibits K", "p: K phosphorylates S at S1"),
         "k/(1+subj_1/K)/(1+subj_0)", "fold", {"modulated_by": ["A"], "inhibited_by": ["U"]},
         {"modulated_by_0": "inhibited_by"})]],
    # Inputs the reaction takes, bound in it or sharing a form, each read as its own.
    *[(*_folded(rows, law, apart=[(apart, "indra_default")]), {"derived": {}, "ways": ways})
      for rows, law, apart, ways in [
        (("x: L inhibits K", "p: K phosphorylates S{!L} at S1"), "k/(1+subj_0)", "b: L binds S",
         {"L": -1}),
        *[((*rows, "p: K phosphorylates S at S1"), law, "j: J phosphorylates S at S5",
           {"S{pS5, -pS1}": -1, "S{-pS1}": 1}) for rows, law in (
            (("x: S{pS5, -pS1} inhibits K", "y: S{-pS1} activates K"), "k*subj_1/(1+subj_0/K)"),
            (("y: S{-pS1} activates K", "x: S{pS5, -pS1} inhibits K"), "k*subj_0/(1+subj_1/K)"))],
        (("x: S{-pS1, !D} inhibits K", "y: D activates K", "p: K phosphorylates S{!D} at S1"),
         "k*subj_1/(1+subj_0/K)", "b: D binds S", {"S{-pS1, !D}": -1, "D": 1})]],
    (*_folded(("x: S{-pS1} activates K", "p: S{-pS1} -> S{pS1} by K"),
              "k*(1+subj_0/K)/(1+obj_to/K)^2"), {"ways": {"S{-pS1}": 1}}),
    # M, whose loss is folded away, may be lost by another row too.
    (*_folded(("d: X decreases M", "p: M phosphorylates E at S1", "z: M is produced"),
              "k/(1+subj_0)", apart=[("u: U decreases M", "indra_default"),
                                     ("m: M is produced", "indra_default")]),
     {"implied": {"inhibited_by": ["X"]}, "derived": {}}),
    # A second source from the reaction's substrate, in a form of it, or with another beside it.
    *[(*_folded((a, b), "k*(1+subj_0)", apart=[("f: F phosphorylates S at S5", "indra_default")]),
       {"implied": {"activated_by": ["J"]}, "derived": {}}) for a, b in [
        ("a: S{pS5} -> P by J", "b: S -> P by K"), ("a: S -> P by J", "b: S{pS5} -> P by K"),
        ("a: S + A -> P by J", "b: S -> P by K"), ("a: S -> P + X by J", "b: S -> P by K")]],
    # K, read only, by the row it makes the reaction in.
    *[(*_folded(("a: K -> R by J", "r: R inhibits S", "z: K phosphorylates S{activity:on} at S1"),
                law, policy=policy),
       {"implied": {"inhibited_by": ["J"], "activated_by": ["K"]}, "derived": {}})
      for policy, law in [
        ("fold", "k*enz/(1+subj_0)"),
]],
    # A rate that can go negative, or pass a pole, has no direction for S either.
    *[(*_folded(("x: S{-pS1} activates K", "p: K phosphorylates S at S1"), law),
       {"ways": {"S{-pS1}": None}}) for law in ("k*(K-subj_0)", "k/(K-subj_0)")],
    # An autophosphorylation docked on, a row fed with no subject, a binding's
    # target, a catalyst binding its substrate and a co-product, each signed by its rows; an input
    # of a step mass action carries, its read unclaimed.
    (*_folded(("i: IKBA binds NFKB", "k: IKK phosphorylates IKBA{!NFKB} at S32",
               "d: IKBA{pS32} is degraded", "m: NFKB{~IKBA} moves from cytoplasm to nucleus",
               "z: IKBA{-pS32} is produced"), "k*enz_1"),
     {"implied": {"activated_by": ["IKK"]}, "derived": {}}),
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
    # A step's substrate saturating, and a composite's catalyst, which mass
    # action carries; a molecule made new beside its taken form; a move with no `from`; an
    # autophosphorylation folded.
    *[(*_folded(rows, law, policy=policy, apart=apart), expect)
      for rows, law, policy, apart, expect in [
        (("a: A1 -> B1", "p: B1 -> C1 by E"), "k*subj_1/(1+obj_from_0_0/K)", "fold", [],
         {"ways": {}}),
        (("a: E + S -> ES", "p: ES -> E + B"), "k", "fold", [], {"ways": {}}),
        (("a: A{pS1} -> B", "z: B -> A"), "k", "fold",
         [("q: K phosphorylates A at S1", "indra_default")], {"implied": {}}),
        (("t: TF increases P{@cytoplasm}", "m: P moves to nucleus", "r: P{@nucleus} increases G",
          "z: P is degraded"), "k*subj_0", "fold", [], {"implied": {"activated_by": ["TF"]}}),
        (("t: R autophosphorylates at Y1", "p: R{pY1} phosphorylates S at S1"), "k*enz_0", "fold",
         [], {"implied": {"activated_by": ["R"]}}),
      ]],
    # A substrate read beside the input among its forms, not signed, so said.
    (*_folded(("x: S{pS5, -pS1} inhibits K", "p: S{-pS1} -> S{pS1} by K"),
              "k*subj_1*obj_from/(1 + subj_0/K)",
              apart=[("q: Q phosphorylates S at S5", "indra_default")]),
     {"ways": {"S{pS5, -pS1}": None}}),
    # Opposing conversions feeding a control row; Michaelis-Menten rows and a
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
    # A step feeding one of two forms of a name the last row takes, by state
    # or by location.
    *[(*_folded(rows, "k", apart=apart), {"implied": {}})
      for rows, apart in [
        (("a: X -> A{pS1}", "z: A{pS1} + A{-pS1, pT2} -> C"),
         [("r: L phosphorylates A at T2", "indra_default")]),
        (("a: X -> A{@nucleus}", "z: A{@nucleus} + A{@cytoplasm} -> C"), []),
      ]],
    # The folded catalyst read stands for the form its row takes, its start
    # state written or not.
    *[(*_folded(rows, f"k*{role}"), {"implied": {"activated_by": [name]}})
      for rows, role, name in [
        (("m: TF{@cytoplasm} moves from cytoplasm to nucleus", "t: TF{@nucleus} increases M"),
         "agent", "TF"),
        (("d: TF{-pS1} is phosphorylated at S1", "t: TF{pS1} increases M"), "sub", "TF"),
        (("m: NFKB{~IKB} moves from cytoplasm to nucleus", "t: NFKB{@nucleus} increases M"),
         "agent", "NFKB"),
      ]],
    # A way back, spelt as its row writes it or not, signed down beside a step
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
    # A way back spelt with the start state; a second kinase beside a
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
        *[(("b: X binds K", drain, "p: X{!K} autophosphorylates at Y1"), "k/(1+subj/K)",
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
    # A ping-pong or a relay written in states before a further row, each
    # half-step turning with it; the second kinase of what a row apart reads; the start forms
    # spelt where another row turns them back.
    *[(*_folded(rows, law, apart=apart), {"implied": implied})
      for rows, law, apart, implied in [
        (("a: E{-pS1} + A -> E{pS1} + P", "c: E{pS1} + B -> E{-pS1} + Q", "d: Q is degraded"),
         "k", [], {}),
        (("a: HK{-pH1} + ATP -> HK{pH1} + ADP", "b: HK{pH1} + RR{-pD1} -> HK{-pH1} + RR{pD1}",
          "x: RR{pD1} increases GENE"), "k*obj_from_0_0*obj_from_1_0*obj_from_1_1", [],
         {"activated_by": ["HK", "ATP"], "modulated_by": ["RR"]}),
        (("j: J phosphorylates S at S1", "p: K phosphorylates S at S1"), "k*enz_0",
         [("q: S{pS1} phosphorylates M at S2", "indra_default")], {"activated_by": ["J"]}),
        (("k: K phosphorylates S{-pS2} at S1", "j: J phosphorylates S{pS1} at S2",
          "q: PP dephosphorylates S{pS2} at S1"), "k*enz_0*enz_1", [],
         {"activated_by": ["K", "J"]}),
        (("a: R{-pY1} binds L", "b: K phosphorylates R{!L} at Y1",
          "z: R{!L, pY1} -> R{pY1} + L"), "k*enz", [], {"activated_by": ["K"]}),
        (("a: K binds S{-pS1}", "z: K{!S} -> K{~S} + S{pS1, ~K}"), "k", [], {}),
      ]],
    # A way back with no subject, on the substrate's path or the
    # catalyst's, left to the constant; a binding written as a conversion, read by what it takes.
    *[(*_folded(rows, law), {"implied": implied}) for rows, law, implied in [
        (("k: K phosphorylates S at S1", "d: S{pS1} -> S{-pS1}", "p: S{pS1} is degraded"),
         "k*enz_0", {"activated_by": ["K"]}),
        (("x: SOS activates RAS", "d: RAS{activity:on} -> RAS{activity:off}",
          "p: RAS{activity:on} activates RAF"), "k*subj_0", {"activated_by": ["SOS"]}),
        (("a: EGF{~EGFR} + EGFR{~EGF} -> EGFR{!EGF}", "p: EGFR{!EGF} phosphorylates SHC at Y317"),
         "k*obj_from_0_0", {"activated_by": ["EGF"]}),
      ]],
    # A source of the catalyst going round, as `by` it; a complex named any
    # way; four bindings; a phosphorylation before a bond; an unspelt move's round trip; ways back
    # with no subject; a detour no step; a product a row apart takes; a dotted partner; a bound
    # product's free form made apart; a near-mirror way back; a second source read; a spelt step.
    *[(*_folded(rows, law, apart=apart), {"implied": implied})
      for rows, law, apart, implied in [
        (("a: K phosphorylates E at S1", "b: E{pS1} + S -> ES", "z: ES -> E{pS1} + P"), "k*enz", [],
         {"activated_by": ["K"]}),
        (("b: CALM binds CAMK", "a: CAMK{!CALM} + S -> ES", "d: ES -> CAMK{!CALM} + P"),
         "k*members_0_0", [], {"activated_by": ["CALM"]}),
        (("a: X increases K", "b: K + S -> KS", "z: KS -> K + P", "y: K is degraded"), "k*subj", [],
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
    # A catalyst a step gives back, read after it; a way back with no subject driving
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
            "d: A{@nucleus} phosphorylates S at T2", "z: A{@cytoplasm} is produced"), law,
           "q: Q phosphorylates C at S1", implied)
          for bind, free, law, implied in [
              ("a: A binds C", "c: A{!C} -> C + E{pT2}", "k/(1+members_1_0)",
               {"inhibited_by": ["C"]}),
              ("a: A + C -> AC", "c: AC -> C + E{pT2}", "k/(1+obj_from_1_0)",
               {"inhibited_by": ["C"]})]]]],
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
          "m: NFKB{~IKB} moves from cytoplasm to nucleus", "z: TF increases IKB"), "k/(1+subj_3/K)",
         {"inhibited_by": ["TF"]}, {}),
        *[(("b: X binds K binds Y", "p: K{~X} phosphorylates S at S1"), f"k/(1+members_{i}_0)",
           {"modulated_by": [x]}, {"modulated_by_0": "inhibited_by"})
          for i, x in ((0, "X"), (2, "Y"))],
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
    (*_folded(("r0: MDM2 inhibits P53", "r1: P53 increases MDM2", "r2: P53 increases BAX",
               "z: MDM2 is degraded"), "k*subj_2"), {"implied": {"activated_by": ["P53"]}}),
    # An input the reaction takes, a direction not shown claimed nothing of, and a reactant
    # catalysing it left to mass action.
    ([(("x: A{-pS1} inhibits E", "r: E phosphorylates A at S1"), "fold")],
     [_rate_of("Phosphorylation", "piecewise(k*subj_0, subj_0 < K, 2*k*subj_0)", "k", "K")],
     {"implied": {}, "ways": {"A{-pS1}": None}}),
    (*_folded(("a: D -> A by K", "b: A + B -> D + C by B"), "k"),
     {"implied": {}, "ways": {"B": 1}}),
    ([(("a: EGFR binds EGF", "z: EGFR{!EGF} binds EGFR{!EGF}"), "fold")],
     [_rate_of("Complex", "k", "k")], {}),
])
def test_a_chain_builds(rows, definitions, expect):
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
    # A path leads on past a step making some of what the reaction does (NADH), not all of it, of
    # the NAD a later one takes too.
    (("a: A + NAD -> D + NADH by E", "b: D activates F", "c: D + NAD -> B + NADH by F"),
     "A() + NAD() + NAD() >> B() + NADH() + NADH() @ k*amount(subj_{a})", "ac",
     {"modulated_by": ["E"]}),
    # P undoes what the reaction makes, as PTEN does beside PI3K.
    (("j: J phosphorylates S at S2", "d: P dephosphorylates S{pS1} at S2",
      "p: K phosphorylates S{pS2} at S1"), "S(S1='u', S2='u') >> S(S1='p', S2='p') "
     "@ k*amount(enz_{j})*amount(enz_{p})/(1+amount(enz_{d}))", "jp",
     {"activated_by": ["J", "K"], "inhibited_by": ["P"]}),
    # A row on neither the reaction's way nor a path to it is refused.
    (("i: A -> B by E", "a: B -> C by K", "b: Y3 -> Y4 by L"), "A() >> C() @ k*amount(subj_{b})",
     None, r"more of what rows \['b'\]"),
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
    # A step that also takes what the reaction makes works both ways.
    (("q: A -> X by P", "p: X -> A{mut:V600E} by K"), "k*subj_0", "A -> A{mut:V600E}",
     {"modulated_by": ["P"]}),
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
    """A loop is no claim of its own; where it changes nothing, its rows off the ways
    through the last row turn back those on them."""
    built, definitions = _folded(rows, law)
    end = _end(_build(built, *definitions))
    assert (reaction and said(end),
            _kinds(end)) == (reaction, implied)


_HK, _GPI = "h: GLC + ATP -> G6P + ADP by HK", "g: G6P -> F6P by GPI"


#: Chains by a rate law: the rows, the law, the reaction (None: not checked), the kinds of its
#: inputs, the rows bound apart, the seeds. And those refused, each with what it is told.
_BUILDS, _REFUSED = [], []
_BUILDS += [(*case, (), ()) for case in [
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
     {"activated_by": ["HK"], "inhibited_by": ["PGM"]}),
    # A drain of the catalyst going round, read.
    (("a: E + S -> ES", "b: ES -> E + P", "d: F decreases E", "u: P -> Z",
      "z: E is produced"), "k/(1+subj)", "S -> Z",
     {"inhibited_by": ["F"]}),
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
    # A phosphatase in two rows, read, as its one row.
    (("a: K phosphorylates S at S1", "f: F + S{pS1} -> FS", "g: FS -> F + S{-pS1}",
      "z: S{pS1} -> P"), "k*obj_from_0_1*enz", "S -> P",
     {"activated_by": ["K"], "inhibited_by": ["F"]}),
]]


_REFUSED += [
    (("a: E + B -> ES", "b: ES -> E + B{pS1}", "z: B moves from cytoplasm to membrane"), "k", (),
     r"row 'a' .*: E, an input of it, is read nowhere"),
    *[(("a: E + S -> ES", "b: ES -> E + P", "d: E is degraded", "u: P -> Z", *more), rate, (),
        match)
      for rate, more, match in (
        ("k", (), r"rows \['d'\] remove E, and none makes it: .*`E\{\.\.\.\} is produced`"),
        ("k*obj_from_0_0", ("z: E is produced",), r"reads E, .* rows \['z'\], .* \['d'\]"))],
    # A loop making the product from another substrate is a second way, as its row alone is.
    (("g: G3P + NAD -> BPG + NADH", "l: X + NADH -> MAL + NAD", "m: OAA + NADH -> MAL + NAD"),
     "k*obj_from_0_1*obj_from_1_1", (),
     r"by row 'l', its rows do another way, `G3P \+ X -> BPG \+ MAL`"),
]


_KS, _FS = "a: K phosphorylates S at S1", ("f: F + S{pS1} -> FS", "g: FS -> F + S{-pS1}")
_MM = ("a: E + S -> ES", "b: ES -> E + P", "d: ES is degraded", "u: P -> Z", "z: TF increases E")
_GAP = ("n: N + R{gtpbound:on} -> NR", "m: NR -> N + R{gtpbound:off}", "g: G is a GEF for R",
        "z: R{gtpbound:on} -> P")
_GK = ("a: K + S{-pS1} -> KS", "b: KS -> K + S{pS1}", "c: P + S{pS1} -> PS",
       "d: PS -> P + S{-pS1}", "e: S{pS1} phosphorylates T at Y5")
_TO_NUCLEUS = "e: ERK{pT185} moves from cytoplasm to nucleus"


_BUILDS += [(*case, (), ()) for case in [
    # The catalyst going round drained, given back by the last row; or in the complex drained.
    (("d: F decreases E", "a: E + S -> ES", "c: ES -> E + P",
      "z: E is produced"), "k/(1+subj)", "S -> P",
     {"inhibited_by": ["F"]}),
    (_MM, "k*subj*obj_from_1_0", "S -> Z", {"activated_by": ["TF"]}),
    ((*_MM[:-1], "z: E is produced"), "k*obj_from_1_0", "S -> Z", {}),
    ((_KS, *_FS, "d: FS is degraded", "z: S{pS1} -> P", "y: TF increases F"),
     "k*enz/(1+subj)", "S -> P", {"activated_by": ["K"], "inhibited_by": ["TF"]}),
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
      "d: D + ADP -> B + ATP by F", "z: ATP is degraded"), "k*(1+subj_2)", "C + NAD -> A + NADH",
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
]]


_REFUSED += [(*case[:2], (), case[2]) for case in [
    (_MM, "k", r"TF, an input of it, is read nowhere: read it by its role \(`subj`\)"),
    ((_KS, *_FS, "d: FS is degraded", "z: S{pS1} -> P", "y: TF increases F"), "k*enz",
     r"TF is read nowhere: read it by its role \(`subj`\)"),
    (_GAP, "k", "N, an input of it, is read nowhere"),
    (_GK, "k", r"K, an input of it, is read nowhere"),
]]


_PTPN = ("c: LYN phosphorylates FCER1G at Y65", "a: PTPN6 binds FCER1G{pY65}",
         "d: PTPN6{!FCER1G} -> PTPN6{~FCER1G} + FCER1G{-pY65, ~PTPN6}",
         "p: FCER1G{pY65, ~PTPN6} is degraded")


_BUILDS += [(*case, (), ()) for case in [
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
    # A degraded molecule lets go what it is bound to.
    (("c: K binds I{-pT14}", "d: J decreases I", "p: K{~I} phosphorylates S at S1",
      "z: I{-pT14} is produced"), "k*subj_1", None, {"activated_by": ["J"]}),
    # A way back of the last row, in two rows as in one; one taking any form is a source too.
    (("b: F + S{pS1} -> FS", "c: FS -> F + S{-pS1}", "p: K phosphorylates S at S1"),
     "k/(1+obj_from_0_0)", None, {"inhibited_by": ["F"]}),
    (("a: A -> B by J", "b: C -> A by Z", "p: B -> C by K"), "k/(1+subj_1)", "A -> C",
     {"inhibited_by": ["Z"]}),
    (("b: F + S{pS1} -> FS", "c: FS -> F + S{-pS1}", "x: F activates K",
      "p: K phosphorylates S at S1"), "k/(1+obj_from_0_0)", None, {"modulated_by": ["F"]}),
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
]]


_REFUSED += [(*case[:2], (), case[2]) for case in [
    # A row beside the reaction turning what it makes back into what it takes, of something else.
    (("a: ADP + ADP -> ATP + AMP", "b: ATP + GLC -> ADP + G6P", "z: AMP -> IMP"), "k",
     "taken back by row 'b', `ATP [+] GLC -> ADP [+] G6P`, which changes more than it does"),
    # One binding, from either partner, in either type.
    (("b: A binds D", "z: D binds A"), "k*(1+members_0_0)", "rows 'b' and 'z' are one statement"),
    (("b: A binds D", "z: A + D -> D{!A}"), "k*(1+members_0)",
     "rows 'b' and 'z' are one statement"),
    # One spelling as another: the move is asked for beside either phosphatase.
    *[(("a: K phosphorylates S{@nucleus} at S1", "m: S moves from cytoplasm to nucleus", b,
        "p: S{pS1} increases G"), law, r"row 'm' .*: S, an input of it, is read nowhere")
      for b, law in [("b: PP dephosphorylates S at S1", "k*enz_0/(1+enz_2)"),
                     ("b: S{pS1} -> S{-pS1} by PP", "k*enz/(1+subj_2)")]],
    # The advice names what the binding leaves in the model, or what to bind apart.
    (("r0: MDM2 inhibits P53", "r1: P53 increases MDM2", "r2: P53 increases BAX",
      "z: MDM2 is degraded"), "k",
     r"P53 is read nowhere: read it by its role .*, or bind the row apart"),
    (("a: G -> H by E", "b: H inhibits E", "z: H -> L by F"), "k",
     "row 'b' .*G is read nowhere"),
    (("j: P is produced", "p: S -> P by K"), "k",
     r"nothing in common with row 'j' but what it makes"),
    # Of rows undoing each other, the one joining molecules drives the reaction, by its partner.
    (("b: S + X -> SX", "u: SX -> S + X", "p: S -> P by K"), "k",
     r"row 'b' .*: X, an input of it, is read nowhere"),
    (("a: E + S -> ES", "i: ES + I -> ESI", "j: ESI -> ES + I", "c: ES -> E + P"), "k",
     r"row 'i' .*: I, an input of it, is read nowhere"),
    # Rows undoing each other that share nothing with the reaction.
    (("a: C + D -> CD", "b: CD -> C + D", "z: K phosphorylates S at S1"), "k",
     r"more of what rows \['a', 'b'\] do changes neither"),
    # A row making the product from something else, whatever reads what it makes beside.
    (("a: A -> P + X", "b: X activates K", "z: S -> P by K"), "k*obj_from_0",
     "by row 'a', its rows do another way"),
    (("a: A -> P + K", "z: S -> P by K"), "k*obj_from_0",
     "by row 'a', its rows do another way"),
    (("a: GLC -> G6P by HK1", "z: GLC + ATP -> G6P + ADP by HK2"), "k*subj_0",
     "by row 'a', its rows do another way, `GLC -> G6P`"),
]]


_BUILDS += [(*case[:4], (), case[4]) for case in [
    # An enzyme acts in the form its row writes: the mark another row leaves is its way out.
    (("a: AKT phosphorylates FOXO1{@nucleus} at T24",
      "b: FOXO1{pT24} moves from nucleus to cytoplasm", "z: FOXO1{@nucleus} increases G6PC"),
     "k/(1+enz_0/K)", None, {"inhibited_by": ["AKT"]}, ["FOXO1{@nucleus}"]),
    (("a: GSK3B phosphorylates MYC at T58", "b: FBXW7 decreases MYC{pT58}",
      "z: MYC increases CCND2", "y: MYC{-pT58} is produced"), "k/(1+enz_0*subj_1/K)", None,
     {"inhibited_by": ["GSK3B", "FBXW7"]}, []),
    (("a: EGF activates EGFR", "d: CBL decreases EGFR{activity:on}",
      "z: EGFR phosphorylates GAB1 at Y627",
      "y: EGFR{activity:off} is produced"), "k*(1+subj_0/K)/(1+subj_1)", None,
     {"activated_by": ["EGF"], "inhibited_by": ["CBL"]}, []),
    (("a: MTOR phosphorylates ULK1 at S757", "b: PRKAA1 activates ULK1{-pS757}",
      "z: ULK1 phosphorylates ATG13 at S318"), "k*(1+subj/K)/(1+enz_0/K)", None,
     {"inhibited_by": ["MTOR"], "activated_by": ["PRKAA1"]}, []),
    (("b: RAS binds RAF{-pS259}", "k: AKT phosphorylates RAF at S259",
      "z: RAF{!RAS} phosphorylates MEK at S218"), "k*members_0_0/(1+enz_1/K)", None,
     {"activated_by": ["RAS"], "inhibited_by": ["AKT"]}, []),
    # A partner of the form a row takes away.
    (("a: ATM phosphorylates TP53 at S15", "b: MDM2 binds TP53{-pS15}",
      "z: TP53{~MDM2} increases CDKN1A"), "k*sub*(1+enz_0/K)/(1+members_0_1/K)", None,
     {"activated_by": ["ATM", "TP53"], "inhibited_by": ["MDM2"]}, []),
    # A complex lost lets go no more of its members; one let go is bound again, no more than it was.
    (("b: KEAP1 binds NFE2L2", "c: CUL3 decreases NFE2L2{!KEAP1}",
      "z: NFE2L2{~KEAP1} increases HMOX1",
      "y: NFE2L2 is produced"), "k/(1+members_0_0*subj_1/K)", None,
     {"inhibited_by": ["KEAP1", "CUL3"]}, []),
    (("a: NFKBIA{!RELA} -> RELA by IKBKB", "d: NFKBIA binds RELA",
      "e: RELA{~NFKBIA} moves from cytoplasm to nucleus", "z: NFKBIA is produced"),
     "k*(1+subj/K)", None, {"activated_by": ["IKBKB"]}, []),
    (("a: IKBKB decreases NFKBIA{!RELA}", "d: NFKBIA binds RELA",
      "e: RELA{~NFKBIA} increases IL6", "z: NFKBIA is produced"), "k*members_1_1*(1+subj_0/K)",
     None, {"activated_by": ["IKBKB", "RELA"]}, []),
    (("a: MDM2 binds TP53", "c: TP53{!MDM2} is degraded"), "k*members_0_0", "TP53 -> nothing",
     {"activated_by": ["MDM2"]}, []),
    # A row degrading what the reaction makes, or takes, is a drain, none of its steps.
    (("b: X binds K", "d: D decreases X{!K}", "p: X{!K} autophosphorylates at Y1"),
     "k/(1+subj/K)", "K + X -> X{pY1, !K}", {"inhibited_by": ["D"]}, []),
    (("a: L -> X by E", "b: X binds L", "c: X{!L} is degraded"), "k*subj_0", "L -> nothing",
     {"modulated_by": ["E"]}, []),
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
    # A step using up the enzyme of another may do either.
    (("a: J phosphorylates KIT at Y703", "z: KIT{-pY703} phosphorylates KIT{pY703} at Y823"),
     "k*(1+enz_0)", "KIT -> KIT{pY703, pY823}", {"modulated_by": ["J"]}, []),
    (("a: X -> Y by J", "z: Y -> Z by X"), "k*(1+subj_0)", "X -> Z", {"modulated_by": ["J"]}, []),
    (("a: GLC -> G6P by HK1", "b: GLC -> G6P by HK2", "z: G6P activates CHREBP"),
     "k*(1+subj_0)*(1+subj_1)", None, {"activated_by": ["HK1", "HK2"]}, []),
]]


_REFUSED += [(*case[:2], (), case[2]) for case in [
    # An enzyme acts in the form its row writes, not one another row leaves it in.
    (("a: RAF phosphorylates MEK at S218", "z: MEK phosphorylates ERK at T185"), "k*enz_0",
     r"more of what rows \['a'\]"),
    (("w: WEE1 phosphorylates CDK1 at Y15", "c: CDC25 dephosphorylates CDK1 at Y15",
      "z: CDK1 phosphorylates RB at S807"), "k*enz_1/(1+enz_0)",
     r"more of what rows \['w', 'c'\]"),
    (("m: J phosphorylates S{-pT5} at S1", "k: K phosphorylates S{pS1} at T5", "z: S{pS1} -> P"),
     "k*enz_0/(1+enz_1/K)", r"more of what rows \['k'\]"),
    (("g: SOS1 is a GEF for KRAS", "x: RAF1 binds KRAS{activity:on}",
      "z: RAF1{!KRAS} phosphorylates MEK1 at S218"), "k*gef*members_0_1",
     r"more of what rows \['g'\]"),
    # A step making a molecule off, with nothing turning it on.
    (("x: X inhibits C", "y: D -> C{activity:off} by Y", "z: C{activity:on} -> B"), "k/(1+subj_0)",
     r"the nearest they come is `C\{activity:on\} -> B`"),
]]


_BUILDS += [
    # A bond a step's row writes, and the last leaves out, is the substrate's; what a degradation
    # writes bound it lets go.
    (("p: IKK phosphorylates IKB{!NFKB} at S32", "z: IKB{pS32} is degraded"), "k*enz",
     "IKB{!NFKB} -> NFKB", {"activated_by": ["IKK"]}, ["b: NFKB binds IKB"], []),
    (("a: AXIN binds BCAT", "b: BCAT{!AXIN} binds BTRC", "z: BCAT{!BTRC} is degraded"), "k",
     "BCAT -> nothing", {}, [], []),
    (("a: R{-pY1} binds R{-pY1}", "p: R{!R} autophosphorylates at Y1", "z: R{pY1} is degraded"),
     "k", "R -> nothing", {}, [], []),
    # A bond, or a mark, the last row writes and an earlier leaves out is there before it.
    (("a: BTRC binds IKB{pS32, !NFKB}", "z: IKB{!BTRC, !NFKB} is degraded"), "k*members_0_0",
     "IKB{pS32, !NFKB} -> NFKB", {"activated_by": ["BTRC"]}, ["b: NFKB binds IKB"],
     ["IKB{pS32}"]),
    (("p: RAF phosphorylates MEK{!KSR} at S218", "z: MEK{pS218, !KSR} phosphorylates ERK at T185"),
     "k*enz_0*sub_0", None, {"activated_by": ["RAF", "MEK"]}, ["b: KSR binds MEK"], []),
    # A partner let go is read as the complex it left.
    (("b: PSM decreases IKB{!NFKB}", "n: IKB binds NFKB", "c: NFKB{~IKB} increases IL6",
      "z: IKB is produced"), "k*subj_0", None, {"activated_by": ["PSM"]}, [], []),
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
    # Putting back the activity the reaction spends uses up what it makes of that.
    (("x: SOS is a GEF for RAS",
      "r: RAS{gtpbound:on} + D{activity:off} -> RAS{gtpbound:off} + D{activity:on}"),
     "k/(1+gef_0)", None, {"inhibited_by": ["SOS"]}, [], ["RAS{gtpbound:on}"]),
]


_REFUSED += [(*case[:2], (), case[2]) for case in [
    # What takes a by-product away faster makes no more of the product.
    (("i: THIO inhibits NEP", "a: CTF -> AICD + AB by GSEC", "z: NEP decreases AB"),
     "k*subj_2/(1+subj_0/K)", r"more of what rows \['i'\] do changes neither"),
    # A row binding what every other takes bound or free changes nothing.
    (("a: KSR binds RAF", "b: KSR binds MEK", "z: RAF phosphorylates MEK{!KSR} at S218"), "k*enz",
     r"more of what rows \['a'\]"),
    (("a: MEK binds ERK", "b: MEK phosphorylates ERK at T185",
      "c: ERK moves from cytoplasm to nucleus",
      "z: ERK{pT185, @nucleus} phosphorylates ELK1 at S383"), "k*enz_1",
     r"more of what rows \['a'\]"),
    # Nor does a loss of another form than the one lost; a source of what is made is another
    # reaction.
    (("b: K decreases A{pS1}", "e: A{-pS1} is degraded"), "k*subj", r"more of what rows \['b'\]"),
    (("j: J increases P", "h: G increases ADP", "z: S + ATP -> P + ADP by K"),
     "k*subj_2*(1+subj_0/K)*(1+subj_1/K)", "nothing in common with row 'j' but what it makes"),
    (("j: J increases P", "l: L increases Q", "p: S -> P + Q by K"),
     "k*subj_2*(1+subj_0)*(1+subj_1)", "nothing in common with row 'j' but what it makes"),
    # M, active as K makes it, stands for no row of K, written so or not.
    (("a: K activates M", "b: M inhibits K", "z: M phosphorylates E at S2"), "k*enz",
     r"row 'a' folds .* K, an input of it, is read nowhere"),
]]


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
    (("a: X increases K", "b: K + S -> KS", "z: KS -> K + P", "y: K is degraded"), "k*subj",
     {"activated_by": ["X"]}),
    (("x: K phosphorylates S at S1", "a: CYC + S{pS1} -> C", "p: C phosphorylates M at S2",
      "z: S{-pS1} is produced"),
     "k*enz_0", {"activated_by": ["K"]}),
    (("x: K activates A", "y: A inhibits E", "r: A{activity:on} -> B by E"), "k*subj_0",
     {"activated_by": ["K"]}),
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
    (("a: X increases K", "b: K + S -> KS", "z: KS -> K + P", "y: K is degraded"), "k",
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
     r"given how much E there is, .*rows \['c'\] change nothing else"),
    # What turns an enzyme off beside what turns it back, its activity turned too.
    *[(("a: X activates E", "b: S -> P by E", "c: E -> EX by K", "d: EX -> E by J"), law,
       f"{x}(, an input of it,)? is read nowhere")
      for law, x in (("k*subj_1*subj_3", "K"), ("k*subj_1/(1+subj_2)", "J"))],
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
            rf"more of what rows \['{rows[0][0]}'\] .* one form, every state of it")):
        _build(built, *definitions)


@pytest.mark.parametrize("rows, law, reaction, implied", [
    # What a row leaves unwritten the scheme writes, so its reaction is the one meant; its row
    # takes what that makes too.
    (("a: E + S -> ES", "d: ES -> E + S{pS1}"), "k*obj_from_0_0", "S -> S{pS1}",
     {"activated_by": ["E"]}),
    (("a: E + S{-pS1} -> ES", "d: ES -> E + S{pS1}"), "k*obj_from_0_0", "S -> S{pS1}",
     {"activated_by": ["E"]}),
    (("q: A -> X by P", "p: X -> A{pS1} by K"), "k*subj_0", "A -> A{pS1}",
     {"modulated_by": ["P"]}),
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
     None, {"modulated_by": ["B", "C"]}),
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
     r"more of what rows \['a'\]"),
    # A site the scheme leaves out is none of what it takes, so K may feed back through it.
    (("a: K phosphorylates S at S5", "x: S{pS5} inhibits J", "z: J phosphorylates S at S1"),
     "Phosphorylation",
     "sub(mod_2='off') >> sub(mod_2='on') @ k*amount(enz_2)/(1 + amount(enz_0))",
     {"inhibited_by": ["K"], "activated_by": ["J"]}),
    (_XY, "Conversion", "obj_from_0() + obj_from_1() >> obj_to_0() + obj_to_1() @ k",
     "is two its rows run apart: write one of `X -> Y` and `S -> P`"),
    # K1 turns the S the reaction takes, which goes by how much there is of that.
    *[(("a: K1 phosphorylates S at T3", f"d: {s} + ATP -> S{{pT3, pS2}} + ADP by K5"),
       "Conversion", "obj_from_0_1(S2='u') + obj_from_1_1() >> obj_to_0_1() + obj_to_1_1() @ "
       "k/(1 + amount(enz))", r"rows \['a'\] do is turn it .*state: bind")
      for s in ("S{-pT3}", "S{-pT3, -pS2}")],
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
    """L, let go of the R{!L} that a row binding it makes, comes of nothing where
    that row only drives the reaction."""
    rows = ("b: L binds R", "z: R{!L} + S -> R{~L} + L + P")
    scheme = "obj_from_1_1() >> {}obj_to_2_1() @ k*(1+amount(members_0_0))"
    assert _kinds(_end(_build([(rows, "fold")], _scheme(
        "Conversion", scheme.format(""), "k", policy="fold")))) == {"activated_by": ["L"]}
    with pytest.raises(MechanismError, match="the nearest they come is `S -> P`"):
        _build([(rows, "fold")], _scheme(
            "Conversion", scheme.format("obj_to_1_1() + "), "k", policy="fold"))


_NONE, _RAISES, _LOWERS, _EITHER, _UNSOLVED = (
    influence.Effect[name] for name in ("NONE", "RAISES", "LOWERS", "EITHER", "UNSOLVED"))


def _network(over, rows, step=-1):
    """The network of ``over``, its reaction row ``step``'s."""
    taken, made = taken_and_made(over[step])
    return influence.network(over, rows, Composed(taken, made),
                             frozenset({range(len(over))[step]}))


@pytest.mark.parametrize("partner", ["Q", "Zq"])
def test_a_complex_the_joint_rule_makes_is_read_apart_whatever_its_partner_is_called(partner):
    """What a chain ending in a binding folds away is told by forms, not names."""
    _build([(("b: C -> S", f"z: S binds {partner}"), "fold"),
            ((f"y: S{{!{partner}}} phosphorylates M at S1",), "indra_default")],
           _rate_of("Complex", "k", "k"))


def test_a_way_through_starts_from_a_seeded_mutant():
    """A mutant the model seeds is a form it starts in."""
    rows, definitions = _folded((
        "a: K1 phosphorylates S{mut:V600E} at S1", "d: PP dephosphorylates S{mut:V600E} at S1",
        "p: S{mut:V600E, pS1} -> P by K2"), "k*enz_0/(1+enz_1/K)")
    end = _end(_build(rows, *definitions, seeds=[
        ("S", Agent("S", mutations=[MutCondition("600", "V", "E")]), 1.0)]))
    assert (end.steps, _kinds(end)) == (
        ("a", "p"), {"activated_by": ["K1"], "inhibited_by": ["PP"]})


def test_signs_are_kept_per_statement_not_per_grounding():
    """Two rows alike but for a name (sharing a grounding), or for the side of a
    conversion a molecule is on, are signed apart."""
    def over(*rows, grounded=()):
        stmts = stmts_from_json([with_defaults(_row(r)["statement"]) for r in rows])
        for agent in (a for s in stmts for a in s.real_agent_list() if a.name in grounded):
            agent.db_refs = {"HGNC": "19383"}
        return tuple(stmts)

    influence._known.clear()
    for target, effect in (("S", _LOWERS), ("S_oe", _NONE), ("S", _LOWERS)):
        net = _network(over(f"x: T inhibits {target}", "p: S phosphorylates T at Y1",
                            grounded=("S", "S_oe")), ["x", "p"])
        assert (net.drives(0, []), net.sign(Agent("T"), {0})) == (bool(effect), effect)
    for conversion, effect in (("r1: M3 -> M1 + M2 by E", _RAISES),
                               ("r1: M2 + M3 -> M1 by E", _LOWERS),
                               ("r1: M3 -> M1 + M2 by E", _RAISES)):
        net = _network(over(conversion, "p: K phosphorylates M2 at S1"), ["r1", "p"])
        assert net.sign(Agent("E")) is effect


@pytest.mark.parametrize("sites, most, kinds, unsolved, unfollowed", [
    (4, influence._MOST_TERMS, "activated_by", False, False), (3, 10, "modulated_by", True, False),
    (7, influence._MOST_TERMS, "modulated_by", False, True)])
def test_a_chain_of_too_many_forms_is_unsigned_not_refused(
        sites, most, kinds, unsolved, unfollowed, monkeypatch):
    monkeypatch.setattr(influence, "_MOST_TERMS", most)
    influence._known.clear()
    at = range(1, sites + 1)
    rows, definitions = _folded((
        *(f"b{i}: K{i} phosphorylates S at S{i}" for i in at),
        f"z: S{{{', '.join(f'pS{i}' for i in at)}}} phosphorylates T at Y1"),
        "*".join(["k", *(f"enz_{i - 1}" for i in at)]))
    end = _end(_build(rows, *definitions))
    assert _kinds(end) == {kinds: [f"K{i}" for i in at]}
    assert (bool(end.unsolved), end.unfollowed) == (unsolved, unfollowed)


@pytest.mark.parametrize("most", [influence._MOST_TERMS, 20])
def test_a_network_answers_alike_however_often_it_is_asked(most, monkeypatch):
    """What is asked of it, and what of that takes too many terms, changes no later answer."""
    monkeypatch.setattr(influence, "_MOST_TERMS", most)
    over = tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in (
        "a: K phosphorylates S at S1", "b: J phosphorylates S at S2",
        "c: P dephosphorylates S at S1", "z: S{pS1, pS2} phosphorylates T at Y1")]))
    xs = [Agent(name) for name in "KJPS"]

    def answers(net, order):
        got = {i: (net.sign(xs[i]), net.counts(xs[i], xs), net.takes_part(xs[i]),
                   i < 3 and net.drives(i, xs)) for i in order}
        return [got[i] for i in range(4)]

    def anew():
        influence._known.clear()
        return _network(over, ["a", "b", "c", "z"])

    net = anew()
    assert net.narrowed is net.flow
    first = answers(net, range(4))
    effects = [effect for effect, *_ in first]
    assert _UNSOLVED in effects if most == 20 else effects == [_RAISES, _RAISES, _LOWERS, _RAISES]
    assert answers(net, range(4)) == answers(net, (3, 1, 0, 2)) == answers(
        anew(), (2, 3, 0, 1)) == first


def test_a_dimer_forms_alike_whatever_its_halves_carry():
    """Two receptors that differ meet either way round, and a ligand on either half of a dimer is
    one of its two ways on: else EGF, turning EGFR{pY1068} over, would lower what it raises."""
    over = tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in (
        "l: EGF binds EGFR", "d: EGFR{!EGF} binds EGFR{!EGF}",
        "t: EGFR{!EGFR} autophosphorylates at Y1068",
        "z: EGFR{pY1068} phosphorylates SHC at Y317")]))
    net = _network(over, ["l", "d", "t", "z"])
    assert net.sign(over[0].members[0]) is _RAISES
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
    assert _network(over, ["a", "d"]).sign(over[1].enz) is _RAISES


def test_a_by_product_other_rows_make_tells_nothing_of_the_reaction():
    """NADH turns C over without ATP, sparing it for A's kinase, though less ADP is made."""
    over = tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in (
        "a: C + ATP -> B + ADP by G", "b: C + NADH -> B + NAD by G",
        "c: A{-pS1} + ATP -> A{pS1} + ADP by F")]))
    assert _network(over, ["a", "b", "c"]).sign(over[1].obj_from[1]) is _RAISES


@pytest.mark.parametrize("rows, steps, read, part", [
    (("a: AKT1 inhibits RAF1", "p: PEBP1 binds RAF1",
      "r: RAF1{~PEBP1} phosphorylates MAP2K1 at S218"), {2}, ("RAF1", "PEBP1", "AKT1"),
     "RAF1{~PEBP1}"),
    (("x: ES -> W by X", "a: E + S -> ES", "b: ES -> E + P"), {1, 2}, ("E", "X"), "ES"),
])
def test_all_of_a_molecule_is_signed_with_what_is_a_part_of_it_free(rows, steps, read, part):
    """With RAF1{~PEBP1} as it is, more RAF1{activity:off} would leave less of it active, and with
    ES, more E would do nothing."""
    over = tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in rows]))
    net = influence.network(over, [r[0] for r in rows], Composed(
        taken_and_made(over[min(steps)])[0][-1:], taken_and_made(over[-1])[1][-1:]),
        frozenset(steps))
    x, *others, part = (Agent._from_json(notation.parse_agent(y)) for y in (*read, part))
    assert net.sign(x, None, [x, *others, part]) is net.sign(x, None, [x, *others]) is _RAISES


def test_more_of_a_molecule_may_be_more_of_any_of_its_forms():
    """More of the E that Q shuts off keeps more E{activity:on} in D."""
    over = tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in (
        "a: Q inhibits E", "e: E + E -> D", "f: S -> P by E")]))
    assert _network(over, ["a", "e", "f"]).sign(over[0].obj) is _EITHER


@pytest.mark.parametrize("seed", range(60))
def test_a_determinant_is_all_its_products_added_up(seed, monkeypatch):
    """Column by column, or one row for each column, every way round, multiplied out: of reactions
    that take several, two at one rate, and of flows, ever slower where the amount is kept."""
    of, bits = np.random.default_rng(seed), influence._BITS
    size, turns, kept = of.integers(1, 5), of.integers(1, 6), seed % 2
    does, takes = of.integers(-2, 3, (turns, size)), of.integers(0, 3, (turns, size))
    if kept:
        does[:, 0] = -does[:, 1:].sum(1)
    does, takes = (np.vstack([of, np.eye(size, dtype=int)]) for of in (does, takes))
    rates = [{1 << bits * int(at): int(v) for at, v in zip(of.integers(1, 5, n), (1, 2))}
             for n in of.integers(1, 3, turns)]
    rates += [{(1 << bits * (5 + i)) + kept: 1} for i in range(size)]

    every: Counter = Counter()
    for rows in permutations(range(size)):
        terms = {0: round(np.linalg.det(np.eye(size)[list(rows)]))}
        for col, row in enumerate(rows):
            more: Counter = Counter()
            for (a, v), r in product(terms.items(), range(len(rates))):
                for b, w in rates[r].items():
                    more[a + b] += int(does[r, row] * takes[r, col]) * v * w
            terms = more
        every.update(terms)
    every = {by: v for by, v in every.items() if v and by & influence._SLOW <= 1}
    assert influence._determinant(does, takes, rates, 1) == every
    assert influence._vanishes(does, takes, rates, 1) == (not every)
    assert influence._determinant(does / 6, takes, rates, 1).keys() == every.keys()
    monkeypatch.setattr(influence, "_MOST_TERMS", 3)
    assert influence._determinant(does, takes, rates, 1) in (None, every)


@pytest.mark.parametrize("seed", range(8))
def test_a_change_goes_as_it_is_told_wherever_the_steady_state_is_stable(seed):
    """At whatever amounts and constants what it is over is positive: of networks where the first
    amount makes more of itself, the first two one amount kept in every other."""
    of, bits, told = np.random.default_rng(seed), influence._BITS, 0
    while told < 5:
        size, turns, kept = of.integers(2, 5), of.integers(2, 6), seed % 2
        net, takes = np.zeros((turns, size), int), np.zeros((turns, size), int)
        for r in range(turns):
            takes[r, of.choice(size, 1 + of.integers(2), replace=False)] = 1
            net[r] = of.integers(-1, 2, size) * takes[r]
            net[r, of.integers(size)] += 1
        takes[0], net[0] = np.eye(size, dtype=int)[[0, 0]]
        if kept:
            net[:, 1] = -net[:, 0]
        flow, goal, its = np.eye(size, dtype=int), of.integers(size), of.integers(turns)
        does = np.vstack([np.column_stack([-net, 0 * takes[:, 0]]), np.column_stack(
            [flow, flow[goal]]), [*-net[its], 0]])
        takes = np.vstack([np.pad(takes, ((0, 0), (0, 1))), np.pad(flow, ((0, 0), (0, 1))),
                           [0] * size + [1]])
        rates = [{sum(1 << bits * (1 + int(i)) for i in [*np.nonzero(t)[0], size + r]): 1}
                 for r, t in enumerate(takes[:turns])]
        rates += [{(1 << bits * (1 + i)) + (kept and i < 2): 1} for i in range(size)]
        terms = does, takes, [*rates, rates[its]], kept
        change = influence._determinant(*terms)
        if influence.Effect.of(change) is not _EITHER or not (
                sign := influence._stable(*terms).sign):
            continue
        told += 1
        whole = influence._determinant(does[:, :-1], takes[:, :-1], *terms[2:])
        for at in of.integers(0, 12, (200, size + turns)).tolist():
            up, over = (sum(v << sum((by >> bits * (1 + i) & influence._SLOW) * n
                                     for i, n in enumerate(at)) for by, v in its.items())
                        for its in (change, whole))
            assert over <= 0 or up * sign > 0


def _row_signs(over, rows):
    """What each row but the last, turning faster, does to the flux of the last's reaction."""
    flow = _network(over, rows).flow
    effects = [flow.flux(None, {j}, *flow.limiting()) for j in range(len(over) - 1)]
    assert [flow.moves(None, {j}, *flow.limiting()) for j in range(len(over) - 1)] == [
        bool(effect) for effect in effects]
    return effects


def test_a_degradation_takes_its_complex_apart_and_feeds_nothing():
    """`K{!X} is degraded` drains the X{!K} the last row acts as, letting X
    go; taking A away, `D decreases A` competes with `A -> K` but feeds it nothing."""
    def over(*rows):
        return tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in rows]))

    influence._known.clear()
    rows = ("b: X binds K", "d: K{!X} is degraded", "p: X{!K} phosphorylates S at S1")
    assert _row_signs(over(*rows), ["b", "d", "p"])[1] is _LOWERS
    rows = ("d: D decreases A", "c: A -> K", "r: K phosphorylates E at S1")
    assert _row_signs(over(*rows), ["d", "c", "r"]) == [_LOWERS, _RAISES]
    net = _network(over(*rows), ["d", "c", "r"])
    assert [net.fed(Agent(x), k) for k, x in enumerate("AAK")] == [set(), set(), {1}]


_E9, _J10 = "e: E phosphorylates K at S9", "j: J phosphorylates K{pS9} at S10"


@pytest.mark.parametrize("rows, signs", [
    # What drains the K a path brought takes back no more than it brought.
    (("a: A -> K by E", "j: J phosphorylates K at S9", "d: D decreases K{pS9}", "p: K"),
     [_RAISES, _LOWERS, _LOWERS]),
    # A mark that leads to a loss lowers what acts in any state (GSK3B's on MYC, before FBXW7's).
    ((_E9, "j: J phosphorylates K{pS9} at S10", "d: D decreases K{pS10}", "p: K"),
     [_LOWERS, _LOWERS, _LOWERS]),
    ((_E9, "b: K{pS9} binds L", "d: D decreases K{!L}", "p: K"), [_LOWERS, _LOWERS, _LOWERS]),
    ((_E9, "m: K{pS9} moves from cytoplasm to nucleus", "d: D decreases K{@nucleus}",
      "p: K{@cytoplasm}"), [_LOWERS, _LOWERS, _NONE]),
    # ... nor gives back the K{-pS9} E used up, by a loss of K that J's K{pS9} escapes.
    ((_E9, _J10, "d: D decreases K{-pS10}", "p: K{-pS9}"), [_LOWERS, _NONE, _LOWERS]),
    (("a: A -> K by E", "j: J phosphorylates K at S9", "m: K moves from cytoplasm to nucleus",
      "d: D decreases K{pS9, @nucleus}", "p: K{@cytoplasm}"), [_RAISES, _NONE, _LOWERS, _NONE]),
    # A, given back as it starts, the state J took it in, is put back.
    (("j: J phosphorylates A at S1", "a: A{pS1} -> B by U", "b: B -> A by V", "p: A{-pS1}"),
     [_LOWERS, _RAISES, _RAISES]),
    (("a: E + S{pS1} -> ES", "b: ES -> E + S", "p: S{-pS1}"), [_RAISES, _RAISES]),
    # Of three binding each other, one may be kept from the second by the third.
    (("a: X -> Z by E", "b: X binds L binds Y", "p: X{~L}"), [_EITHER, _EITHER]),
    (("a: E decreases Y", "b: X binds L binds Y", "p: Y{~X}"), [_EITHER, _EITHER]),
])
def test_a_path_gives_back_nothing_it_took_and_takes_nothing_it_gave(rows, signs):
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
    """A step folded away needs what it takes formed or seeded."""
    def statements(*rows):
        return [_row(r)["statement"] for r in rows]

    step = statements("k: K phosphorylates M{pS5} at S1", "p: M{pS1} phosphorylates E at S1")
    with pytest.raises(MechanismError, match=r"reads `amount\(M\(S5='p'\)\)`, but nothing"):
        _chain(step, "k*enz_0*sub_0")
    seeded = Agent("M", mods=[ModCondition("phosphorylation", "S", "5")])
    assert _end(_chain(step, "k*enz_0*sub_0", seeds=[("M", seeded, 1.0)])).rows == ("r1", "r2")


def test_a_chain_takes_its_seeds_as_its_rows_need_them():
    """A mutant need takes the mutant; two docking sites of one pair are two
    rules. A bound need takes its complex from either side; a loop takes a seed
    to start it."""
    def statements(*rows):
        return [_row(r)["statement"] for r in rows]

    mutant = statements("k: K phosphorylates M{mut:V600E} at S1",
                        "p: M{mut:V600E, pS1} phosphorylates T at Y1")
    with pytest.raises(MechanismError, match=r"reads `amount\(M\(V600='E'\)\)`, but nothing"):
        _chain(mutant, "k*enz_0*sub_0", seeds=[("M", Agent("M"), 1.0)])
    v600e = Agent("M", mutations=[MutCondition("600", "V", "E")])
    assert _end(_chain(mutant, "k*enz_0*sub_0", seeds=[("M", v600e, 1.0)])).rows == ("r1", "r2")
    docked = statements("a: GRB2 binds EGFR{pY1068}", "b: GRB2 binds EGFR{pY1173}",
                        "p: GRB2{!EGFR} phosphorylates SOS at S1")
    sites = [(f"E{y}", Agent("EGFR", mods=[ModCondition("phosphorylation", "Y", y)]), 1.0)
             for y in ("1068", "1173")]
    assert _end(_chain(docked, "k*(members_1_0 + members_1_1)", seeds=sites)).rows == (
        "r1", "r2", "r3")
    # A bound need seeded from either side; a loop started by a seed; the
    # mutant a folded catalyst is made from read, not wild type.
    bound = statements("k: K phosphorylates M{!X} at S1", "p: M{pS1} phosphorylates A at S1")
    for one, other in (("M", "X"), ("X", "M")):
        seed = Agent(one, bound_conditions=[BoundCondition(Agent(other))])
        assert _end(_chain(bound, "k*enz_0*sub_0", seeds=[("MX", seed, 1.0)])).rows == ("r1", "r2")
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


#: Chains and what each is answered with: its rows and scheme, the rows bound apart, the seeds, the
#: kinds of its inputs or the refusal, and whether those are all it has.
_CORPUS = []
_CORPUS += [(*case, True) for case in [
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
    *[(rows, scheme, [], [], f"{x}, an input of it, is read nowhere") for x, rows, scheme in (
        ("IKB", ("a: IKB binds NFKB", "b: NFKB{!IKB} is degraded", "c: NFKB{~IKB} increases TNF",
                 "z: NFKB is produced"), "None >> obj_2() @ k"),
        ("L", ("a: L binds R", "b: R{!L} is degraded", "c: R phosphorylates S at S1",
               "z: R is produced"), "sub(mod_2='off') >> sub(mod_2='on') @ k"))],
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
     r"rows \['a', 'b'\] do is turn it from or into another state"),
    # A scheme taking a molecule in a state goes by how much of that there is, which leaves a row
    # turning it into another nothing to do; one that leaves the state out goes by all there is.
    *[(("k: K phosphorylates S at S1", "z: S{-pS1} -> P"), f"{s}() >> P() @ k/(1+amount(enz))",
       apart, [], verdict) for s, verdict in (
        ("obj_from", r"S\{-pS1\} there is, .* rows \['k'\] do is turn it"),
        ("S", {"inhibited_by": ["K"]})) for apart in ([], ["o: K phosphorylates S at S1"])],
    *[(("x: X binds S", first), f"{s} @ k*amount({by})/(1+amount(members_0_0))", [], [], verdict)
      for first, s, by, verdict in (
        ("a: S{~X} -> P by E", "S() >> P()", "subj",
         {"activated_by": ["E"], "inhibited_by": ["X"]}),
        ("a: S{~X} -> P by E", "S(x=None) >> P()", "subj",
         r"S\{~X\} there is, .* rows \['x'\] do is turn it .*another state: write `S\(\)`"),
        # What it makes, so written, X binds too.
        ("a: E phosphorylates S{~X} at S1", "S(S1='u', x=None) >> S(S1='p', x=None)", "enz",
         {"activated_by": ["E"], "inhibited_by": ["X"]}))],
    # A state its rows take a molecule in, and none of them turns, is written.
    (("a: K phosphorylates S at S1", "b: S{pS1, mut:V600E} -> P"),
     "sub_0(mod_0='off') >> obj_to_1() @ k*amount(enz_0)", [], ["S{mut:V600E}", "S"],
     r"also turns `S -> P`, .* the states they take, `S\{-pS1, mut:V600E\}`"),
    # Read, what the steps make on the way leaves the rows before it nothing to change.
    (("k: K phosphorylates S at S1", "q: K phosphorylates S{pS1} at S2"),
     "sub_0(mod_0='off', mod_1='off') >> sub_0(mod_0='on', mod_1='on') @ k*amount(sub_1)", [], [],
     r"given how much S\{pS1\} there is, which its rate reads, rows \['k'\] change nothing"),
    # A state no site takes is refused by name, as a one-row scheme's is.
    (("s: SOS is a GEF for RAS", "m: RAS{gtpbound:on} activates RAF"),
     "obj_1(activity='off') >> obj_1(activity='active') @ k*amount(gef)", [], [],
     r"state 'off' RAF's site 'activity' does not take; .*\['inactive', 'active'\]"),
    # What a scheme may write instead is said.
    (("a: A + X -> B", "b: B -> C"), "obj_from_0() + obj_from_1_0() >> obj_to_0_1() @ k", [], [],
     "write its item, then its row's position: `obj_from_0_0` or `obj_from_0_1`"),
]]


@pytest.mark.parametrize("rows, scheme, apart, seeds, wrong", [
    # Made, taken away or seeded elsewhere, a form the binding folds away is no claim of its.
    (_ES, "S() >> P() @ k*amount(obj_from_0_0)", ["n: Y -> ES", "i: ES activates Q"], [], None),
    (_ES, "S() >> P() @ k*amount(obj_from_0_0)", [], ["ES"], None),
    ((_K_AT_PT5, "g: S{pS1} increases G"), "None >> obj_1() @ k*amount(enz)*amount(sub)",
     ["t: T phosphorylates S at T5", "o: J phosphorylates S{-pT5} at S1"], [], None),
    (("d: X decreases M", "p: M phosphorylates E at S1", "z: M is produced"),
     "sub(mod_1='off') >> sub(mod_1='on') @ k/(1+amount(subj))", ["t: T increases M"], [], None),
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


_CORPUS += [(*case[:2], (), (), case[2], True) for case in [
    # A row's rule turning back an earlier one is told by the rows' order, not BioNetGen's.
    (("l: EGF binds EGFR", "g: EGFR{!EGF} binds GRB2", "s: GRB2{!EGFR} binds SOS1"),
     "EGF(egfr=None) + EGFR(egf=None, grb2=None) + GRB2(egfr=None, sos1=None) + SOS1(grb2=None) "
     ">> EGF(egfr=1) % EGFR(egf=1, grb2=2) % GRB2(egfr=2, sos1=3) % SOS1(grb2=3) @ k", {}),
    (("x: S binds X", "y: S{!X} binds Y", "z: S{!X, !Y} binds Z"),
     "S(x=None, y=None, z=None) + X(s=None) + Y(s=None) + Z(s=None) "
     ">> S(x=1, y=2, z=3) % X(s=1) % Y(s=2) % Z(s=3) @ k", {}),
    # What the reaction takes raises it by mass action: a rate saturating in it is no reversal.
    *[(("b: E binds S{-pT1}", _ES_CIS[1]), _T1 + rate, {"activated_by": ["E"]}) for rate in (
        "k*amount(members_0_0)/(k + amount(members_1_0))", "k*amount(members_0_0)"
        "*amount(members_1_0)/(k + amount(members_1_0)^2)*amount(members_1_0)",
        "k*amount(members_0_0)")],
    (("b: E binds S{-pT1}", _ES_CIS[1]), _T1 + "k*amount(members_0_0)/amount(members_1_0)^2",
     r"by row 'b', S\{-pT1\} raises its reaction, but its net rate falls as S\{-pT1\} rises"),
    (("i: S{-pS1} inhibits K", "p: K phosphorylates S at S1"),
     _T1 + "k*amount(enz)/(1 + amount(subj))", {"activated_by": ["K"]}),
    (("i: S{-pS1} inhibits K", "p: K phosphorylates S at S1"),
     _T1 + "k*amount(enz)*(1 + amount(subj))",
     r"S\{-pS1\} lowers its reaction, but its net rate rises as S\{-pS1\} rises, beside what mass"),
    # The substrate and the product at once are no one input, but of an enzyme of its own kind.
    *[(_ES_CIS, _T1 + f"k*amount(members_0_0){rate}",
       r"reads S, which counts both the S\{-pT1\} its reaction takes and the S\{pT1\} it makes")
      for rate in ("*amount(sub)", "/(1+amount(sub))")],
    # Taken by the reaction, it need not be read beside the molecule it binds; else it must.
    (_ES_CIS, _T1 + "k", r"nothing carrying its effect: E, an input of it, is read nowhere"),
    (("b: sorafenib binds RAF", "p: RAF{~sorafenib} phosphorylates MEK at S218"),
     _T1 + "k*amount(members_1_0)", "sorafenib, an input of it, is read nowhere"),
    # What a refusal tells to write.
    (("r: E phosphorylates S at T20", "c: C inhibits E"),
     "sub(mod_0='off') >> sub(mod_0='on') @ k*amount(enz)",
     r"row 'c' folds into its rate .*: C, an input of it, is read nowhere"),
    (("a: A -> B", "b: B -> C", "c: C inhibits E"), "A() >> C() @ k",
     r"more of what rows \['c'\] do changes neither"),
    (("i: ERK{pT185} increases D", "d: D dephosphorylates ERK at T185", "z: D is degraded"),
     "sub(mod_1='on') >> sub(mod_1='off') @ k*amount(subj)",
     r"takes `ERK\{pT185\}`, which nothing forms: seed it"),
    (("b: EGF binds EGFR", "t: EGFR{!EGF} autophosphorylates at Y1068"),
     "members_1_0(mod_1='off') >> members_1_0(mod_1='on') @ k*amount(members_0_0)",
     r"Autophosphorylation is none: write the site itself \(`Y1068='u'`, `Y1068='p'`\)"),
]]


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
    """A form a folded row takes, that no row forms and nothing seeds."""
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
_WNT = {"activated_by": ["CREBBP", "PPP2CA"], "inhibited_by": ["GSK3B", "BTRC"]}
_IN = "CTNNB1(loc='cytoplasm', S33='u') >> CTNNB1(loc='nucleus', S33='u') @ k*amount(subj)*"
_BOUND = r"given how much A\{!B\} and B there is, which its rate reads, rows \['b'\] change nothing"
_HUMP = "k*(1+amount(enz_0))/(1+amount(enz_0)^2)"  # rises, then falls: against no sign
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
    # One flux through its rows and two ways through them are one reaction: L takes what J's way
    # needs, PP what K's does, each for the other way.
    *[(rows, f"A() >> C() @ k*(amount(subj_{j}) + amount(subj_{x})*amount(subj_3)"
       f"/(1+amount(subj_{y})))", [], [],
       {"activated_by": ["J", "K"], "modulated_by": both}) for rows, j, x, y, both in (
        (_TWO_WAYS, 2, 0, 1, ["L", "PP"]),
        ((*_TWO_WAYS[1:], _TWO_WAYS[0]), 1, 2, 0, ["PP", "L"]))],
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
    *[(("b: J binds S", "t: S{!J} -> P by J", "l: S -> P by K", f"z: {row}"),
       f"S() >> P() @ k*amount(subj_2){law}", [], [], verdict) for row, law, verdict in (
        ("TF increases J", "", "TF, an input of it, is read nowhere"),
        ("TF increases J", "*(1+amount(subj_3))", {"activated_by": ["K", "TF"]}),
        ("J is produced", "", {"activated_by": ["K"]}))],
    # An enzyme bound, as its rows leave it, to what the step reading it does not write.
    (("k: K phosphorylates M{!X} at S1", "c: M{!X} moves from cytoplasm to nucleus",
      "p: M{pS1, @nucleus} phosphorylates A at S1"),
     "sub_2(mod_2='off') >> sub_2(mod_2='on') @ k*amount(enz_0)*amount(agent)",
     ["x: M binds X"], ["M{pS1, @nucleus}"], {"activated_by": ["K", "M"]}),
    (_ISO, "S() >> P() @ k*(amount(obj_from_0_0)+amount(subj_2))", [], [],
     {"activated_by": ["J", "K"]}),
    # Ways back, in names as in states.
    *[(rows, f"{s} >> {p} @ k*amount(subj_1)*amount(subj_2)/(1+amount(subj_0))", [], [],
       {"inhibited_by": [x], "activated_by": [y, z]}) for rows, s, p, x, y, z in (
        (_PLC, "PIP2()", "DAG() + IP3()", "PI3K", "PTEN", "PLC"),
        (("a: S{-pS1} -> S{pS1} by K", "b: S{pS1} -> S{-pS1} by PP", "l: S{-pS1} -> D by J"),
         "S()", "D()", "K", "PP", "J"))],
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
     r"more of what rows \['x'\]"),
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
    # How often a catalyst turns is not known, over however many rows and molecules it acts back.
    *[(("a: AKT phosphorylates GSK3B at S9", "b: GSK3B{pS9} increases Y", *back,
        "z: GSK3B{-pS9} phosphorylates GYS1 at S641"),
       f"GYS1(S641='u') >> GYS1(S641='p') @ {_HUMP}", [], [], {"modulated_by": ["AKT"]})
      for back in (
        ("c: Y -> GSK3B{-pS9}",), ("c: Y + Y -> GSK3B{-pS9}",),
        ("c: Y -> W", "d: W + W -> GSK3B{-pS9}"))],
    # But not where all it turns acts alike, however often.
    (("a: AKT phosphorylates GSK3B at S9", "b: GSK3B{pS9} phosphorylates GSK3B at S21",
      "z: GSK3B{-pS9} phosphorylates GYS1 at S641"),
     f"GYS1(S641='u') >> GYS1(S641='p') @ {_HUMP}*amount(enz_2)", [], [],
     r"more of what rows \['b'\]"),
    # What it makes and what was changed before it make both products between them.
    (("a: C{-pS1} + ATP -> C{pS1} + ADP by B", "b: D + NADH -> B + NAD by F",
      "c: D + ATP -> B + ADP by E"),
     "D() + ATP() >> B() + ADP() @ k*(1+amount(subj_1))/(1+amount(subj_1)^2)*amount(subj_2)"
     "/(1+amount(subj_0))", [], [],
     {"modulated_by": ["B", "F"], "activated_by": ["E"]}),
    (("a: PIP2 -> DAG + IP3 by PLCG", "b: DAG activates PIP5K", "c: PIP -> PIP2 by PIP5K",
      "d: PIP2 -> PIP3 by PI3K"), "PIP() >> PIP3() @ k/(1+amount(subj_0))", [], [],
     {"modulated_by": ["PLCG"]}),
    (("a: EGF binds EGFR", "b: EGFR{!EGF} decreases EGFR",
      "c: EGFR{!EGF} phosphorylates ERK at T185", "z: EGFR is produced"),
     "ERK(T185='u') >> ERK(T185='p') @ k*amount(members_0_0)", [], [], {"activated_by": ["EGF"]}),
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
     {"activated_by": ["X", "Y"], "modulated_by": ["K"]}),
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
    # A row turning what the reaction takes and makes into its enzyme, a form it does not make.
    (("a: EGF activates EGFR", "b: EGFR phosphorylates GRB2 at Y209", "c: GRB2{pY209} binds EGFR"),
     "EGFR(activity='inactive', grb2=None) + GRB2(Y209='u', egfr=None) >> "
     "EGFR(activity='inactive', grb2=1) % GRB2(Y209='p', egfr=1) @ k*amount(enz)/(1+amount(subj))",
     [], [], {"modulated_by": ["EGF"]}),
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
def test_a_chain_answers_alike_whatever_its_agents_carry(
        rows, scheme, apart, seeds, verdict, grounded, monkeypatch):
    """Its agents are named alone or with identifiers, by which INDRA names a site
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
    """`1 - exp(-K)` is never negative, so the X activating K is shown to lower
    the rate beside it."""
    end = _end(_build([(("a: X activates K", "c: S -> P by K{activity:on}"), "fold")], _scheme(
        "Conversion", "obj_from() >> obj_to() @ k*(1 - exp(-amount(obj)))*exp(-amount(subj_0))",
        "k", policy="fold")))
    assert end.derived == {"activated_by_0": "inhibited_by"}


_CORPUS += [(*case, True) for case in [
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
     "has nothing in common with row 'c' and 'd' but what it makes, .* `F6P -> G6P`"),
    (("a: F6P + ATP -> FBP + ADP by PFKL", "b: FBP -> F6P + PI by FBP1",
      "c: FBP -> DHAP + G3P by ALDOA"),
     "F6P() + ATP() >> DHAP() + G3P() + ADP() @ "
     "k*amount(subj_0)*amount(subj_2)/(1+amount(subj_1))", [], [],
     {"activated_by": ["PFKL", "ALDOA"], "inhibited_by": ["FBP1"]}),
    # A drain of the molecule a dimer is made of twice; a dimer's product and drains, each whole.
    (("d: NEDD4 decreases EGFR", "b: EGFR binds EGFR"),
     "EGFR(egfr=None) + EGFR(egfr=None) >> EGFR(egfr=1) % EGFR(egfr=1) @ k/(1+amount(subj))",
     [], [], {"inhibited_by": ["NEDD4"]}),
    # SRC makes the dimer with one mark, and marks it again: both ways.
    *[(("a: EGFR binds EGFR", "b: SRC phosphorylates EGFR{!EGFR} at Y845"),
       f"EGFR(egfr=None, Y845='u') + EGFR(egfr=None, Y845='u') >> EGFR(egfr=1, Y845='{x}') % "
       f"EGFR(egfr=1, Y845='{y}') @ k*amount(enz)", [], [], {"modulated_by": ["SRC"]})
      for x, y in ("pu", "up")],
    (("a: R{pY1, !R{pY1}} -> R{-pY1, !R{-pY1}} by PP",
      "b: R{pY1, !R{pY1}} -> R{pY1, !R{-pY1}} by U"),
     "R(Y1='p', r=1) % R(Y1='p', r=1) >> R(Y1='u', r=1) % R(Y1='u', r=1) @ "
     "k*amount(subj_0)/(1+amount(subj_1))", [], ["R{pY1, !R{pY1}}"],
     r"rows \['b'\] do is turn it"),
    (("a: R{pY1, !R{-pY1}} -> R{-pY1, !R{-pY1}} by K1",
      "b: R{-pY1, !R{-pY1}} -> R{pY1, !R{pY1}} by K2"),
     "R(Y1='p', r=1) % R(Y1='u', r=1) >> R(Y1='p', r=1) % R(Y1='p', r=1) @ "
     "k*amount(subj_0)*amount(subj_1)", [], ["R{pY1, !R{-pY1}}"], {"activated_by": ["K1", "K2"]}),
    # Two rows on a molecule another makes; a kinase of what acts twice; a row taking none of the
    # form the scheme does.
    (("a: I increases U{-pT1, -pT2}", "b: J phosphorylates U at T1",
      "c: W phosphorylates U at T2", "d: S -> P by U{pT1, pT2}", "z: U is degraded"),
     "S() >> P() @ k*amount(subj_0)*amount(enz_1)*amount(enz_2)", [], [],
     {"activated_by": ["I", "J", "W"]}),
    (("m: M -> MP by K", "n: K -> KI by MP", "e: E -> EP by MP"),
     "E() >> EP() @ k*amount(subj_0)*amount(obj_from_0)", [], [],
     r"given how much K there is, which its rate reads, rows \['n'\] change nothing"),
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
     "S() >> P() @ k*amount(subj_0)*amount(subj_2)/(1+amount(subj_1))", [], ["S{pS1}"],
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
     ["m: K binds SC{~S}"], [], r"S\{~SC\} there is, .* rows \['b', 'c'\] do is turn it"),
    (("a: C{!F} -> F{~C} + C{~F}", "b: C{!F} -> F{~C} by K2"),
     "F(c=1) % C(f=1) >> F(c=None) @ k*amount(subj)", ["m: F binds C"], [],
     {"activated_by": ["K2"]}),
    # Another source whose last row turns back a drain; the decay of a side product.
    (("a: S -> A by T", "b: A -> B by K", "c: C -> B by J", "d: B + B -> A by PP"),
     "S() >> A() @ k*(amount(subj_0)+amount(subj_2)*amount(subj_3))/(1+amount(subj_1))", [], [],
     "by row 'c' and 'd', its rows do another way, `2 C -> A`"),
    (("a: T increases A", "b: A -> B by K", "c: A -> D by J", "d: D is degraded"),
     "None >> B() @ k*amount(subj_0)/(1+amount(subj_2))", [], [], r"more of what rows \['d'\]"),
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
     r"more of what rows \['r0'\]"),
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
      "p3: P3 dephosphorylates S at S3", "p4: P4 dephosphorylates S at S4",
      "c: S{pS1, pS2, pS3, pS4} -> R"),
     "S(S1='u', S2='u', S3='u', S4='u') >> R() @ k", [], [],
     "its rows make more forms, or ways through them, than a binding follows"),
    # What a rule gives back is read, however it is written: A{!B}, of which B makes no more then.
    (("b: A binds B", "p: A{!B} phosphorylates S at S1"),
     "enz_1() + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ k*amount(members_1_0)",
     ["q: A binds B"], [], _BOUND),
    (("b: A binds B", "p: A{!B} phosphorylates S at S1"),
     "enz_1() + sub_1(mod_1='off') >> members_1_0(a=1) % members_0_0(b=1) + sub_1(mod_1='on') @ "
     "k*amount(members_1_0)", ["q: A binds B"], [], _BOUND),
    (("b: A binds B", "p: A{!B} phosphorylates S at S1"),
     "members_0_0(b=1) % members_1_0(a=1) + sub_1(mod_1='off') >> enz_1() + sub_1(mod_1='on') @ "
     "k*amount(members_1_0)", ["q: A binds B"], [], _BOUND),
    (("b: A binds B", "p: A{!B} phosphorylates S at S1"),
     "members_0_0(b=1) % members_1_0(a=1) + sub_1(mod_1='off') >> members_1_0(a=1) % "
     "members_0_0(b=1) + sub_1(mod_1='on') @ k*amount(members_1_0)", ["q: A binds B"], [],
     _BOUND),
    (("k: K{pS9} phosphorylates S at S1", "m: S{pS1} phosphorylates T at T1"),
     "K(S9='p') + sub_1(mod_1='off') >> K(S9='p') + sub_1(mod_1='on') @ k", [], ["K{pS9}"],
     {"activated_by": ["K"]}),
    # A folded form, seeded or not; the reaction's own product.
    *[(("r: MEK -> MEKP by RAF", "m: MEKP phosphorylates ERK at T185"),
       "sub(mod_1='off') >> sub(mod_1='on') @ k*amount(subj)*amount(enz)", [], seeds,
       r"given how much MEKP there is, which its rate reads, rows \['r'\] change nothing")
      for seeds in ([], ["MEKP"])],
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
]]


_COST = "taken back by row 'b', .*, which changes more than it does"
_SCAFFOLD = ("b: APBB1 binds APP", "p: K phosphorylates APP{!APBB1} at S1",
             "z: APP{pS1} -> CTF by BACE")


_CORPUS += [(*case[:2], (), (), case[2], True) for case in [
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
     "row 'b' .*B, an input of it, is read nowhere"),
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
    (("g: CLOCK binds BMAL", "p: CLOCK{!BMAL} increases PER", "q: PER decreases BMAL",
      "z: BMAL is produced"),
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
]]


def test_a_rate_moving_against_its_feedback_says_so():
    """S{pS1} inhibiting its own kinase, under a rate that rises with it."""
    rows = ("f: S{pS1} inhibits K", "x: X activates K", "p: K phosphorylates S at S1")
    end = _end(_build([(rows, "fold")], _scheme(
        "Phosphorylation", "sub_2(mod_2='off') >> sub_2(mod_2='on') @ "
        "k*amount(subj_1)*(1+amount(subj_0))", "k", policy="fold")))
    assert _kinds(end) == {"inhibited_by": ["S"], "activated_by": ["X"]}
    assert end.derived == {"inhibited_by_0": "activated_by"}


def test_each_amount_a_rate_reads_rises_alone():
    """EGFR with the EGF as it is, though EGF:EGFR counts as both."""
    rows = ("b: EGF binds EGFR", "k: EGFR{!EGF} phosphorylates SHC1 at Y317")
    end = _end(_build([(rows, "fold")], _scheme(
        "Phosphorylation", "sub(mod_1='off') >> sub(mod_1='on') @ "
        "k*(0.1+amount(members_0_0))/(1+amount(members_1_0))", "k", policy="fold")))
    assert _kinds(end) == {"activated_by": ["EGF", "EGFR"]}
    assert end.derived == {"activated_by_1": "inhibited_by"}


_SPLIT = ("p: PIP2 -> DAG + IP3 by PLCG1", "g: DAG -> PA by DGKA", "i: IP3 -> IP4 by ITPKA")
_TWICE = ("a: ERK + ATP -> ERKp + ADP by MEK", "b: ERKp + ATP -> ERKpp + ADP by MEK2")
_SPRY = ("a: RAF phosphorylates MEK at S218", "b: MEK{pS218} phosphorylates ERK at T185",
         "c: SPRY{pY55} inhibits RAF")
_SPRY_LAW = ("sub_1(mod_1='off') >> sub_1(mod_1='on') "
             "@ k*amount(enz_0)/(1+amount(subj_2)/Ki)")


_CORPUS += [(*case[:3], (), case[3], False) for case in [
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
     r"more of what rows \['c'\]"),
    # F binding the C the steps turn and make anew, letting go of F, is no way back.
    (("a: F binds C", "b: C + NAD -> D + NADH by G", "d: D + NAD -> C + NADH by F"),
     "NAD() + NAD() >> NADH() + NADH() @ k*amount(subj_1)*amount(subj_2)", (),
     r"more of what rows \['a'\]"),
    # Nor is E binding an A others turn bound or free, whatever they spend.
    *[(("a: E binds A", "b: A -> B by E", f"c: {row} by F", "d: B{-pS1} -> B{pS1} by C"),
       "A() >> B(S1='p') @ k*(1+amount(members_0_0))", (), r"more of what rows \['a'\]")
      for row in ("A -> C", "A + NAD -> C + NADH")],
    # An enzyme its complex gives back drives the reaction by a side exit too.
    (("a: K + S -> KS", "b: KS -> K + P", "c: H + K -> HK", "d: HK + I -> H + KI"),
     "S() >> P() @ k/(1+amount(obj_from_0_2))/(1+amount(obj_from_1_3))", (),
     {"inhibited_by": ["H", "I"]}),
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
     r"the nearest they come is `A\{~X\} -> P`"),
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
    *[(("a: S{-pS1} -> S{pS1} by K", "b: S{pS1} -> P by J", "w: S{pS1} -> S{-pS1} by PP"),
       f"S({site}) >> P() @ k*amount(subj_0)*amount(subj_1)/(1+amount(subj_2))", (), verdict)
      for site, verdict in (("S1='p'", r"rows \['a', 'w'\] do is turn it"), (
          "", {"activated_by": ["K", "J"], "inhibited_by": ["PP"]}))],
]]


_PIP2 = ("p: PIP2 -> DAG + IP3 by PLCG1", "g: DAG + ATP -> PA + ADP by DGKA",
         "i: IP3 -> IP4 by ITPKA")


_CORPUS += [(*case[:3], (), case[3], False) for case in [
    # What only uses the product up is no way back, of a making of nothing or of a complex.
    *[((first, last), f"None >> {made}() @ k*amount(subj_0)", (),
       r"rows \['b'\] only use one thing up") for first, last, made in (
        ("a: J increases A", "b: A -> B", "A"), ("a: J increases A", "b: A is degraded", "A"))],
    (("a: K + S -> KS", "b: KS -> K + P", "c: P -> X"),
     "S() >> P() @ k*amount(obj_from_0_0)", (), r"rows \['c'\] only use one thing up"),
    # But for what it takes with it, an inhibitor.
    *[(rows, f"None >> {made}() @ k*amount(subj_0){by}", (), verdict) for rows, made, x in (
        (("a: TP53 increases MDM2", "b: MDM2 + MDMX -> MM"), "MDM2", "MDMX"),
        (("a: J increases E", "b: E + S -> ES"), "E", "S"))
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
      "c: MDM2{~CDKN2A} ubiquitinates TP53 at K370", "z: MDM2 is degraded"),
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
    # An enzyme of a step whose product holds back the other may do either, as what acts by it, but
    # not once the rate reads that product.
    (("p: PIP2 -> DAG + IP3 by PLCG1", "g: DAG -> PA by DGKA", "i: IP3 -> IP4 by ITPKA",
      "f: PA inhibits ITPKA", "r: RHOA activates DGKA"),
     "PIP2() >> PA() + IP4() @ k*amount(subj_4)/(1+amount(subj_3))", (),
     {"activated_by": ["RHOA"], "inhibited_by": ["PA"]}),
    (("a: F6P + ATP -> FBP + ADP by PFKL", "b: CRE + ATP -> PCR + ADP by CKB",
      "c: PCR + ADP -> CRE + ATP by CKM", "h: H89 inhibits CKB"),
     "F6P() + ATP() >> FBP() + ADP() @ k*amount(subj_0)*(1+amount(subj_3))/(1+amount(subj_2))", (),
     r"more of what rows \['b', 'c', 'h'\] do changes neither how fast"),
    (("a: S -> P by E", "f: P inhibits E", "j: J activates E"),
     "S() >> P() @ k*amount(subj_2)/(1+amount(subj_1))", (),
     {"activated_by": ["J"], "inhibited_by": ["P"]}),
    (("p: PIP2 -> DAG + IP3 by PLCG1", "g: DAG -> PA + Y by DGKA",
      "i: IP3 -> IP4 by ITPKA{activity:on}", "f: Y inhibits ITPKA", "d: Y is degraded",
      "r: RHOA activates DGKA"),
     "PIP2() >> PA() + IP4() @ k*(1+amount(subj_5))", (), {"modulated_by": ["RHOA"]}),
    # A step only clearing a by-product tells nothing of it, nor of what clears it.
    *[(("p: PIP2 -> DAG + IP3 by PLCG1", "g: DAG -> PA + Y by DGKA",
        "i: IP3 -> IP4 by ITPKA{activity:on}", "f: Y inhibits ITPKA", "d: Y is degraded"),
       f"PIP2() >> PA() + IP4() @ k{rate}", (), verdict) for rate, verdict in (
        ("*amount(subj_0)", {"activated_by": ["PLCG1"]}),
        ("/(1+amount(subj_3))",
         r"reads Y, and how much Y there is follows from its rows \['g'\]"))],
    (("p: PIP2 -> DAG + IP3 by PLCG1", "g: DAG -> PA + Y by DGKA",
      "i: IP3 -> IP4 by ITPKA{activity:on}", "f: Y activates ITPKA", "d: D decreases Y"),
     "PIP2() >> PA() + IP4() @ k*amount(subj_1)/(1+amount(subj_4))", (),
     {"activated_by": ["DGKA"], "inhibited_by": ["D"]}),
    # What comes back of the substrate is never more than was taken.
    (("a: GSH -> IP3 by MAP2K1", "c: GSH -> PA by RB1", "d: PA -> GSH by MDM2",
      "e: PA + GSH -> MAL"),
     "GSH() >> IP3() @ k*amount(subj_0)*amount(subj_2)/(1+amount(subj_1))", (),
     {"activated_by": ["MAP2K1", "MDM2"], "inhibited_by": ["RB1"]}),
    # What a row gives back of the substrate another took is no source of it.
    (("a: HSC -> MPP by CEBPA", "b: CXCL12 + HSC -> CH", "c: CH -> CQ + MPP",
      "d: CQ -> CXCL12 + HSC"),
     "HSC() >> MPP() @ k*amount(subj_0)*(1+amount(obj_from_0_1))", (),
     {"modulated_by": ["CEBPA"], "activated_by": ["CXCL12"]}),
    # A by-product is no aim, of a reaction making two others too.
    ((*_PIP2, "h: PA -> DAG by PLPP1"),
     "PIP2() + ATP() >> PA() + IP4() + ADP() @ k*amount(subj_1)/(1+amount(subj_3))", (),
     {"activated_by": ["DGKA"], "inhibited_by": ["PLPP1"]}),
    # Turning JAK2 into JAK2X lets go the product it holds, and leaves less to mark it at T702.
    (("c: JAK2 binds BCL2L1", "s: MTOR phosphorylates BCL2L1{pT702, ~JAK2} at T271",
      "j: JAK2 -> JAK2X by AURKB", "w: JAK2 phosphorylates BCL2L1 at T702",
      "d: PTPN11 dephosphorylates BCL2L1 at T702", "z: JAK2 is produced"),
     "BCL2L1(T271='u', jak2=None) >> BCL2L1(T271='p', jak2=None) "
     "@ k*amount(enz_1)*(1+amount(subj_2))/(1+amount(enz_4))", (),
     {"activated_by": ["MTOR"], "inhibited_by": ["PTPN11"], "modulated_by": ["AURKB"]}),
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
     "the nearest they come is `A -> 2 C`"),
    (("a: B -> A", "b: B -> C + C", "c: B + B -> C", "d: A + A -> B + B"), "B() >> C() @ k", (),
     "write one of `B -> 2 C` and `2 B -> C`"),
    (("a: J phosphorylates KIT at Y703", "b: KIT{-pY703} phosphorylates KIT{pY703} at Y823"),
     "None >> sub_0(mod_0=None, mod_1='on') @ k", (), "makes KIT new with its Y703 left open"),
]]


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


_CORPUS += [(*case[:3], (), case[3], False) for case in [
    # A row of the reaction on another state competes, of a molecule taken twice too.
    (("a: R{~HSP90} binds R{~HSP90}", "b: R{pS9} binds HSP90"),
     "members_0_0(S9='u', r=None) + members_1_0(S9='u', r=None) >> members_0_0(S9='u', r=1) % "
     "members_1_0(S9='u', r=1) @ k*(1+amount(members_1_1))", (), {"activated_by": ["HSP90"]}),
    # An input is the form its row reads, not another of the same name the reaction takes.
    (("s: M{@cytoplasm} + S -> P by E{activity:on}", "u: M{@nucleus} activates E",
      "i: M inhibits E"),
     "M(loc='cytoplasm') + S() >> P() @ k*(1+amount(subj_1))/(1+amount(subj_2))", (_AWAY,),
     {"activated_by": ["M"]}),
    (("s: M{@cytoplasm} + S -> P by E", "d: M{@nucleus} inhibits E"),
     "M(loc='cytoplasm') + S() >> P() @ k*amount(subj_0)/(1+amount(subj_1))", (_AWAY,),
     {"activated_by": ["E"], "inhibited_by": ["M"]}),
    # Joining an enzyme for good uses it up; binding it does not, as it acts bound or free.
    *[(("s: M{@cytoplasm} + S -> P by E", f"d: M{{@nucleus}} {how}"),
       f"M(loc='cytoplasm') + S() >> P() @ k/(1+amount({read}))", (_AWAY,),
       verdict) for how, read, verdict in (
        ("+ E -> X", "obj_from_0_1", {"inhibited_by": ["M"]}),
        ("binds E", "members_0_1", r"more of what rows \['d'\]"))],
    # A loss with no enzyme drives nothing where all it changes is the one thing it uses up...
    *[(("s: S -> P by E", f"d: {loss}"), f"S() >> P() @ k*amount(subj_0){by}", (),
       r"rows \['d'\] only use one thing up") for loss, by in (
        ("E -> X", ""), ("S -> Q", ""), ("S -> Q", "*(1+amount(obj_from_0_1))"), ("P -> X", ""))],
    (("m: M moves from cytoplasm to nucleus", "r: M{@cytoplasm} phosphorylates E at S1"),
     "sub(mod_1='off') >> sub(mod_1='on') @ k/(1+amount(agent))", (),
     r"rows \['m'\] only use one thing up"),
    (("c: M -> N", "d: M is degraded", "r: N phosphorylates A at S1"),
     "sub(mod_2='off') >> sub(mod_2='on') @ k/(1+amount(obj_from_0_0))", (),
     r"rows \['c', 'd'\] remove M, and none makes it"),
    (("a: APP -> Z by SYK{@cytoplasm}", "b: SYK moves from cytoplasm to nucleus"),
     "obj_from() >> obj_to() @ k*amount(subj)", (), r"rows \['b'\] only use one thing up"),
    # ...and is driven by what else it takes, or by the row making that one thing.
    *[(("s: S -> P by E", f"d: {loss}"), f"S() >> P() @ k/(1+amount({read}))", (),
       {"inhibited_by": [x]}) for loss, read, x in (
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
    (("k: K phosphorylates S at S1", "u: F decreases S{-pS1}"),
     "S(S1='u') >> S(S1='p') @ k*amount(enz_0)/(1+amount(subj_1))", (),
     {"activated_by": ["K"], "inhibited_by": ["F"]}),
    (("s: S -> P by K{~F}", "d: F + K -> K{!F}"), "S() >> P() @ k/(1+amount(obj_from_0_1))", (),
     {"inhibited_by": ["F"]}),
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
    *[((f"a: EGFR{{-pY1068}} binds {other}", f"b: SRC phosphorylates EGFR{{!{of}}} at Y1068",
        "p: PTPN1 dephosphorylates EGFR at Y1068"),
       "EGFR(Y1068='u') >> EGFR(Y1068='p') @ k*amount(members_1_0)/(1+amount(enz_2))", (),
       {"inhibited_by": ["PTPN1"]}) for of, other in (("EGFR", "EGFR{-pY1068}"),
                                                      ("ERBB2", "ERBB2"))],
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
    # A row making some of the products alone of what the reaction takes is another way, itself or
    # by a step, whatever else it takes.
    *[((_TKT, "b: G3P -> DHAP by TPI1", *xfp),
       "R5P() + X5P() >> S7P() + DHAP() @ k*amount(subj_0)/(1+amount(subj_2))", (), _ANOTHER)
      for xfp in (["c: X5P -> G3P + ACP by XFP"], ["c: X5P + PI -> G3P + ACP by XFP"],
                  ["c: X5P + PI -> XI by XFP", "d: XI -> G3P + ACP"])],
    *[((*([a, b][::way]), "z: I -> P by K"),
       "M() >> Q(S1='p') + P() @ k*(amount(subj_0)+amount(subj_1))", (), _ANOTHER)
      for way in (1, -1) for a, b in [("a: M -> I + Q{pS1} by E", "b: M -> I + Q by F")]],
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
        "c: S -> P by J{~C}", "z: C{-pS1} is produced"), "S() >> P() @ k*amount(enz_0)", (),
       {"activated_by": ["K"]})
      for turns in ("->", "becomes")],
    # A row reads its partner in the state it writes, whether it degrades, converts or marks.
    *[(("w: AKT1 phosphorylates GSK3B{!AXIN1} at S9", f"g: {row}", "c: NTP -> MYC by CTNNB1",
        "z: CTNNB1 is produced"),
       "NTP() >> MYC() @ k*amount(enz_0)", ("x: AXIN1 binds GSK3B",), {"activated_by": ["AKT1"]})
      for row in ("AXIN1{!GSK3B{-pS9}} decreases CTNNB1",
                  "CTNNB1 -> CTNNB1x by AXIN1{!GSK3B{-pS9}}")],
    # A form never there makes nothing (NADH the by-product, whatever row a does to S{ubK3}).
    (("a: S{-acK9} -> S{acK9} by K", "b: S{acK9, -ubK3} + NAD -> S{acK9, ubK3} + NADH by J",
      "c: S{acK9, ubK3} -> S{acK9, -ubK3} by PP"),
     "S(K9='n', K3='n') + NAD() >> S(K9='y', K3='y') + NADH() "
     "@ k*amount(subj_1)/(1+amount(subj_2))", (), {"activated_by": ["J"], "inhibited_by": ["PP"]}),
    # A step drives the reaction but where it uses up what another of its steps needs.
    (("a: OAA + ACCOA -> CIT by CS", "b: CIT -> SUC + GLX by ACEA",
      "c: GLX + ACCOA -> MAL by GLCB", "d: MAL -> OAA by MDH1", "e: SUC -> OAA by SDHA"),
     "ACCOA() + ACCOA() >> OAA() @ k*amount(subj_0)*amount(subj_4)", (),
     {"modulated_by": ["CS"], "activated_by": ["SDHA"]}),
    (("a: GLYCEROL + ATP -> BPG + ADP by GK", "b: BPG + ADP -> PEP + ATP by PGK1",
      "c: PEP + ADP -> PYR + ATP by PKM", "d: BPG activates PKM"),
     "GLYCEROL() + ADP() >> PYR() + ATP() @ k*amount(subj_0)*(1+amount(subj_1))", (),
     {"activated_by": ["GK"], "modulated_by": ["PGK1"]}),
    # A way back on what is bound, or on a form the next step takes as it does any.
    (("a: AKT1 phosphorylates BAD at S136", "y: YWHAZ binds BAD",
      "b: PPP2CA dephosphorylates BAD{!YWHAZ} at S136"), "BAD(S136='u') >> BAD(S136='p') "
     "@ k*amount(enz_0)/(1+amount(members_0_1))/(1+amount(enz_2))", (),
     {"activated_by": ["AKT1"], "inhibited_by": ["YWHAZ", "PPP2CA"]}),
    # What binds the partner a row asks for is the model's to say.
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
    *[(("a: A -> B by E", loss), "A() >> B() @ k*amount(subj_0)", (),
       r"rows \['b'\] only use one thing up")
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
     r"more of what rows \['c'\]"),
    # One turn of the rows, and no more of a complex's members than drive it.
    (("a: A -> B by E", "b: B -> C by F"), "A() + A() >> C() + C() @ k*amount(subj_0)", (),
     "is several turns of its rows: write `A -> C`"),
    (("a: CUL1 binds SKP1 binds SKP2", "b: SKP2{!SKP1} ubiquitinates CDKN1B at K134"),
     "sub(mod_1='off') >> sub(mod_1='on') @ k*amount(members_1_0)/(1+amount(members_0_0))", (),
     {"modulated_by": ["CUL1", "SKP1"]}),
    # A step taking what another way needs, that only a further row brings back, does both.
    (("g: PC -> PA by PLD1", "a: PA -> DAG by LPIN1", "b: PC -> DAG by PLCG1",
      "f: PA activates PLCG1"),
     "PC() >> DAG() @ k*(1+amount(subj_0))*(1+amount(subj_2))*(1+amount(subj_1))", (),
     {"activated_by": ["PLCG1"], "modulated_by": ["PLD1", "LPIN1"]}),
    # P makes a kinase of what is not marked, whether it uses the product up as well or not.
    *[(("a: J phosphorylates B at S1", f"b: {of} -> A by P", "d: A phosphorylates B at S1"),
       f"B(S1='u') >> B(S1='p') @ k*(1+amount(enz_0)){law}", (),
       {"activated_by": ["J"], "modulated_by": ["P"]}) for of, law in (
        ("B", "/(1+amount(subj_1))"), ("B{-pS1}", "*(1+amount(subj_1))"))],
    (("a: A -> K + B", "b: A + B -> A{!B}", "c: B binds D"), "A(b=None) + D(b=None) >> "
     "K() + B(a=None, d=1) % D(b=1) @ k*(1+amount(obj_from_0))", (),
     "row 'b' .*B, an input of it, is read nowhere"),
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
     r"rows \['d'\] remove Y, and none makes it"),
    # One claim in two spellings: turning a new molecule off.
    (("a: TP53 increases CASP3{activity:on}", "b: PARP1 -> PARP1c by CASP3",
      "d: CASP3{activity:on} -> CASP3{activity:off} by XIAP", "z: CASP3 is degraded"),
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
]]


_FOXO = [f"k{i}: {k} phosphorylates FOXO3 at {s}" for i, (k, s) in enumerate((
    ("AKT1", "T32"), ("SGK1", "S253"), ("CDK2", "S315")), 1)]


_CORPUS += [(*case[:3], (), case[3], False) for case in [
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
      "d: RHOA{~ARHGDIA} inhibits SMURF1", "z: ARHGDIA is produced"),
     "RHOA() >> None @ k*amount(obj_3)/(1+amount(subj_2))", (),
     {"activated_by": ["SMURF1"], "inhibited_by": ["CUL3"]}),
    # A mark on what a step takes marked or not changes nothing, cleared as written.
    *[(("a: CDC34 + SIC1 -> CS", "b: CS -> CDC34 + SIC1X", f"c: PPP1CA {turns} CS at S1"),
       "SIC1() >> SIC1X() @ k*(1+amount(enz))", (), r"more of what rows \['c'\]")
      for turns in ("dephosphorylates", "phosphorylates")],
    # What takes the product and makes a step's enzyme of it, in either's one row or two, does both,
    # but uses it up alone where the rate reads that enzyme.
    *[((*rows, "b: P -> E by F"), f"S() >> P() @ {rate}", ("f: J increases E",), kinds)
      for rate, kinds, *rows in (
        ("k/(1+amount(subj_1))", {"modulated_by": ["F"]}, "a: S -> P by E"),
        ("k/(1+amount(subj))", {"modulated_by": ["F"]}, "a: S + E -> P + E"),
        ("k/(1+amount(subj))", {"modulated_by": ["F"]}, "a: S + E -> SE", "c: SE -> P + E"),
        ("k*amount(subj_0)/(1+amount(subj_1))", {"activated_by": ["E"], "inhibited_by": ["F"]},
         "a: S -> P by E"))],
    (("a: S -> P by E", "b: P + F -> PF", "c: PF -> E + F"),
     "S() >> P() @ k/(1+amount(obj_from_1_1))", (), {"modulated_by": ["F"]}),
    (("a: SRC{-pY530} phosphorylates PTK2 at Y576", "d: CSK{!SRC} phosphorylates SRC at Y530"),
     "PTK2(Y576='u') >> PTK2(Y576='p') @ k/(1+amount(enz_1))", ("b: CSK binds SRC",),
     {"inhibited_by": ["CSK"]}),
    # A loss of the product drives nothing, whatever else uses that up, but what it feeds.
    *[(("s: S -> P by E", "d: P -> X", drain), f"S() >> P() @ k*amount({e})/(1+amount({m}))", (),
       r"rows \['d'\] only use one thing up") for drain, e, m in (
        ("c: P -> Y by L", "subj_0", "subj_2"), ("c: P + G -> PG", "subj", "obj_from_1_2"))],
    (("a: A -> D", "b: E phosphorylates A at S1"), "A(S1='u') >> A(S1='p') @ k*amount(enz)", (),
     r"rows \['a'\] only use one thing up"),
    *[((f"s: S -> P by {of}", pair), "S() >> P() @ k*amount(subj)", (),
       r"rows \['e'\] (only use one thing up|do changes neither)") for of, pair in (
        ("E{~E}", "e: E binds E"), ("E", "e: S binds S"), ("E", "e: P binds P"))],
    *[((f"s: S -> P by {of}", pair), "S() >> P() @ k*amount(subj_0)", (),
       r"rows \['e'\] only use one thing up") for of, pair in (
        ("E{~E}", "e: E + E -> E{!E}"), ("E", "e: E + E -> EE"), ("E", "e: S + S -> SS"))],
    (("b: E binds E", "p: E{~E} phosphorylates S at S1"),
     "S(S1='u') >> S(S1='p') @ k*amount(members_0_0)", (), r"rows \['b'\] only use one thing up"),
    (("e: TF increases P", "a: P -> X", "b: X -> P by K"),
     "None >> P() @ k*amount(subj_0)*(1+amount(subj_2))", (),
     r"has nothing in common with row 'a' and 'b' but what it makes"),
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
    (("x: X binds E", "a: S -> P by E{!X}", "d: E -> W by M", "z: E is produced"),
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
     "ERK(T185='u', Y187='u') >> X() @ k*amount(enz_0)", (), {"modulated_by": ["MEK"]}),
    # Doing none of what a reaction making nothing does is no other way to it, in any spelling.
    *[((*step, "b: A + B -> D + C", "c: A + A -> nothing"),
       f"C() + C() >> None @ k/(1+amount(obj_from_1_{i}))", (), {"inhibited_by": ["B"]})
      for i, step in ((1, ("a: C -> A by J",)), (2, ("a: C + J -> JC", "d: JC -> J + A")))],
    # Binding what the scheme takes, bound or free, changes nothing there.
    *[(("a: A -> K + B", "b: A + B -> A{!B}", "c: B binds D"), f"A({free}) + D(b=None) >> "
       f"K() + B({bound}d=1) % D(b=1) @ k*(1+amount(obj_from_0))", (), match)
      for free, bound, match in (("", "", r"more of what rows \['b'\] do changes neither"), (
          "b=None", "a=None, ", "row 'b' .*B, an input of it, is read nowhere"))],
]]


_CORPUS += [(*case[:3], (), case[3], False) for case in [
    # A path tells what all its rows change between them of what the reaction makes, the product's
    # own feedback too, whatever way back is beside it.
    (("a: JAK2 phosphorylates STAT3 at Y705", "b: STAT3{pY705} moves from cytoplasm to nucleus",
      "e: STAT3{@nucleus, pY705} increases SOCS3", "d: SOCS3 inhibits JAK2",
      "c: PTPN2 dephosphorylates STAT3 at Y705", "z: SOCS3 is degraded"),
     "STAT3(loc='cytoplasm', Y705='u') >> STAT3(loc='nucleus', Y705='p') @ k*amount(enz_0)"
     "/(1+amount(subj_2))/(1+amount(enz_4))", ("m: STAT3 moves from cytoplasm to nucleus",),
     {"activated_by": ["JAK2"], "inhibited_by": ["STAT3", "PTPN2"]}),
    (("a: MAP2K1 phosphorylates MAPK1 at T185", "b: MAPK1{pT185} increases DUSP6",
      "c: DUSP6 dephosphorylates MAPK1 at T185", "z: DUSP6 is degraded"),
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
    # Turning what a step takes into what it takes alike is no gain, and using that up no loss to a
    # scheme that does not take it.
    *[(("i: CTNNB1 -> CTNX by CREBBP", "j: BTRC decreases CTNNB1{pS33}",
        "l: GSK3B phosphorylates CTNNB1 at S33"), f"CTNNB1({site}) >> CTNX() @ k*amount(subj_0)"
       "/(1+amount(enz)*amount(subj_1))", (), verdict) for site, verdict in (
        ("", {"activated_by": ["CREBBP"], "inhibited_by": ["BTRC", "GSK3B"]}),
        ("S33='u'", r"more of what rows \['j'\]"))],
    *[(("h: S{-pS1} -> P by K1", other, "y: J phosphorylates S at S1"),
       f"S({site}) >> P() @ k*(amount(subj_0)/(1+amount(enz))+amount(subj_1))", (), verdict)
      for other in ("i: S -> P by K2", "i: S + G -> P + B by K2") for site, verdict in (
        ("", {"activated_by": ["K1", "K2"], "inhibited_by": ["J"]}),
        ("S1='u'", r"rows \['y'\] do is turn it"))],
    # A drain of what another way gives off beside it is on no path to the reaction.
    (("j: AKG -> GLU by GLUD1", "i: AKG + ALA -> GLU + PYR by GPT", "h: PYR -> LAC by LDHA"),
     "AKG() >> GLU() @ k*(amount(subj_0)+amount(subj_1)*amount(subj_2))", (),
     r"more of what rows \['h'\]"),
    # A row on a form the reaction never meets drives it by none it does.
    *[(("h: CHEK2 phosphorylates TP53{-pS15} at S20", *more, "l: COP1 decreases TP53{pS15}"),
       "TP53(S15='u', S20='u') >> TP53(S15='u', S20='p') @ k*amount(enz_0)", (),
       r"more of what rows \['l'\] do changes neither")
      for more in ((), ("j: MDM2 decreases TP53",))],
    # What only its rows make is there from no start, whatever loop is among them.
    (("u: SLC1A5 increases GLU", "j: GLU + NAD -> AKG + NADH by GLUD1", "o: NADH -> NAD by NDUFS1",
      "l: ICT -> AKG by IDH3A"), "ICT() >> AKG() @ k*(amount(subj_0)*amount(subj_1)*amount(subj_2)"
     "+amount(subj_3))", (), "nothing in common with row 'u' and 'j' and 'o' but what it makes"),
    (("u: MVK increases CHOL", "s: CHOL + SOAT1 -> CS", "t: CS -> CE + SOAT1",
      "n: CE -> CHOL by NCEH1", "c: CHOL -> OHC by CYP27A1"), "None >> OHC() @ k*amount(subj_0)"
     "*amount(subj_3)*amount(subj_4)/(1+amount(obj_from_1_1))", (),
     {"activated_by": ["MVK", "NCEH1", "CYP27A1"], "inhibited_by": ["SOAT1"]}),
    # A part of a turn, however it rounds.
    (("a: A + A -> D by E", "d: D -> B + B by F"), "A() >> B() @ k", (), {}),
    (("a: A + A -> B by E", "b: B + B + B -> C + C by F"), "A() + A() + A() >> C() @ k", (), {}),
    # An intermediate is not read, held by what goes round or not, but where the row making it makes
    # what the next needs beside it (NAD).
    *[(rows, scheme, (), verdict) for verdict, rows, scheme in (
        (r"given how much I there is, which its rate reads, rows \['a'\] change nothing", (
            "a: S -> I by F", "b: E + I -> EI", "c: EI -> E + P"),
         "S() >> P() @ k*amount(obj_to_0)"),
        ({"activated_by": ["MAL"]}, (
            "a: OAA + NADH -> MAL + NAD by MDH1", "b: MAL + NAD -> OAAM + NADH by MDH2"),
         "OAA() >> OAAM() @ k*amount(obj_from_0_1)"))],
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
       f"k/(1+amount({read})){by}", (), r"more of what rows \['e'\]")
      for row, read, form in (("P binds N", "members_1_1", "~N"),
                              ("N phosphorylates P at S1", "enz", "-pS1"))
      for made in ("S -> P", f"S -> P{{{form}}}", "TF increases P")
      for more, by in (((), ""), (("d: P + M -> W",), "/(1+amount(obj_from_1_2))"),
                       (("d: P -> S by K",), ""))],
    *[((f"a: S -> P{{{form}}}", f"e: {row}"), f"S() >> {made} @ k/(1+amount({read}))", (),
       {"inhibited_by": ["N"]}) for row, read, form, site in (
        ("P binds N", "members_1_1", "~N", "n=None"),
        ("N phosphorylates P at S1", "enz", "-pS1", "S1='u'"))
      for made in (f"P({site})", "obj_to()" if read == "enz" else "obj_to_0()")],
    # ...and keeps it from a drain that takes it free alone, or gives it to one that takes it bound.
    *[(("a: S -> P", f"d: P{{{form}}} + M -> W", "e: P binds N", *more), f"S() >> P() @ k{n}"
       "/(1+amount(obj_from_1_1))", (), verdict) for form, more, n, verdict in (
        ("~N", (), "*(1+amount(members_1_2))", {"activated_by": ["N"], "inhibited_by": ["M"]}),
        ("!N", ("z: TF increases N",), "/(1+amount(subj_3))", {"inhibited_by": ["M", "TF"]}))],
    # A product made of something else is another way to it, marked or bound too.
    *[(("a: S -> P by E", f"l: {made} by F"), "S() >> P() @ k*amount(subj_0)/(1+amount(subj_1))",
       (), f"by row 'l', {_ANOTHER}")
      for made in ("X -> P", "X -> P{pS1}", "X + N -> P{!N}")],
    *[(("g: G3P + NAD -> BPG + NADH by GAPDH", f"l: X + NADH -> {mal} + NAD by LDH",
        "m: OAA + NADH -> MAL + NAD by MDH1"),
       "G3P() + OAA() >> BPG() + MAL() @ k*amount(subj_0)/(1+amount(subj_1))", (),
       f"by row 'l', {_ANOTHER}") for mal in ("MAL", "MAL{pS1}")],
    # What a row needs unread, whichever of two comes first.
    *[((*rows,), "F() >> D() @ k", (), "row '[ij]' .*[BC](, an input of it,)? is read nowhere")
      for rows in permutations(("h: F -> D", "i: C -> B", "j: B + F -> C + C"))],
    # What a row lets go is named.
    (("s: NFKB{~IKB} moves from cytoplasm to nucleus", "b: IKK phosphorylates IKB{!NFKB} at S32",
      "d: BTRC decreases IKB{pS32}"), "NFKB(loc='cytoplasm', ikb=None) >> NFKB(loc='nucleus', "
     "ikb=None) @ k*amount(enz)*amount(subj)", (),
     r"takes `NFKB\{@cytoplasm, ~IKB\}`, which row 'd' makes"),
]]


_CORPUS += [(*case[:3], (), case[3], False) for case in [
    # What turns, drains or makes only a form the scheme leaves out drives nothing, of a molecule
    # made new too.
    *[(("a: S -> P{-pS1, -pT2} by E", "c: K phosphorylates P at S1", "d: J phosphorylates P at T2",
        f"e: {last}"), f"S() >> P(T2='u', S1='p') @ k*amount(enz_1)/(1+amount(enz_2))*amount({u})",
       (), r"more of what rows \['e'\]") for last, u in (
        ("U dephosphorylates P{pT2} at S1", "enz_3"), ("P{pT2} -> W by U", "subj_3"),
        ("X -> P{pT2, -pS1} by U", "subj_3"))],
    (("a: S -> P{-pS1} by E", "c: K phosphorylates P at S1", "d: N binds P",
      "e: U dephosphorylates P{!N} at S1"),
     "S() >> P(n=None, S1='p') @ k*amount(enz_1)/(1+amount(members_0_2))*amount(enz_3)", (),
     r"more of what rows \['e'\]"),
    # What a row acts by is given round where the rate reads it.
    (("a: E + S -> ES", "b: ES -> E + P", "d: S + M -> W0", "e: ES + N -> W1 + E"),
     "S() >> P() @ k/(1+amount(obj_from_1_2))", (), "row 'e' .*N, an input of it, is read nowhere"),
    # What the scheme leaves unwritten of a product is no claim, nor of what acts on it.
    (("a: S -> P by E", "r: P inhibits E", "b: K phosphorylates P at S1", "f: F inhibits P{pS1}"),
     "S() >> P() @ k/(1+amount(subj_1))*amount(subj_3)*amount(enz)", (),
     {"activated_by": ["K", "F"], "inhibited_by": ["P"]}),
    (("a: S -> P by E", "f: F inhibits P{pS1}"), "S() >> P() @ k*amount(subj_1)", (),
     r"more of what rows \['f'\]"),
    *[(("a: S -> P by E", f"r: {row}", "f: F inhibits P"), "S() >> P(activity='active') @ "
       "k/(1+amount(subj_1))/(1+amount(subj_2))", (), verdict) for row, verdict in (
        ("P inhibits E", {"inhibited_by": ["P"], "modulated_by": ["F"]}),
        ("P{activity:on} inhibits E", {"inhibited_by": ["P", "F"]}))],
    # The loss of what a step takes goes by what the step changes.
    (("c: I is produced", "b: I -> P by U", "a: I is degraded"), "None >> P() @ k*amount(subj)",
     (), {"activated_by": ["U"]}),
    # A loss of one form drives nothing beside that of another, in one row or two.
    *[(("a: S -> P by E", "c: F phosphorylates P at S1", *lost),
       "S() >> P(S1='u') @ k*amount(subj)/(1+amount(enz))", (), left)
      for lost, left in ((("d: P is degraded",), "row 'd' .*P, an input of it, is read"),
                         (("d: P{-pS1} is degraded", "e: P{pS1} is degraded"),
                          r"rows \['d'\] only use one thing up"))],
    # The nearest is what the rows it may take come to.
    (("a: TF increases MDM2", "b: MDM2 binds TP53", "d: BTRC decreases MDM2"),
     "TP53(mdm2=None) >> None @ k*amount(subj_0)*amount(subj_2)", (),
     r"the nearest they come is `TP53\{~MDM2\} -> MDM2\{!TP53\}`"),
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
     r"more of what rows \['d'\]"),
    (("s: S -> P by E", "d: P + P -> D by N"), "S() >> P() @ k/(1+amount(subj_1))", (),
     {"inhibited_by": ["N"]}),
    # Undoing what sends the substrate to a drain works against that, in either spelling.
    *[((f"a: CTNNB1{of} -> CTNX by CREBBP", "b: GSK3B phosphorylates CTNNB1 at S33",
        "c: BTRC decreases CTNNB1{pS33}", "d: PPP2CA dephosphorylates CTNNB1 at S33"),
       f"CTNNB1({site}) >> CTNX() @ k*amount(subj_0)*(1+amount(enz_3))/(1+amount(enz_1))"
       "/(1+amount(subj_2))", (), verdict) for of in ("{-pS33}", "") for site, verdict in (
        ("", _WNT), ("S33='u'", r"rows \['b', 'd'\] do is turn it"))],
    *[(("a: CTNNB1 -> CTNX by CREBBP", "b: AXIN1 binds CTNNB1", "c: BTRC decreases CTNNB1{!AXIN1}",
        "d: TNKS decreases AXIN1", "e: XAV939 inhibits TNKS",
        "z: AXIN1 is produced"), f"CTNNB1({site}) >> CTNX() @ "
       "k*(1+amount(subj_3))/(1+amount(subj_4))/(1+amount(subj_2))", (),
       verdict) for site, verdict in (
        ("", {"activated_by": ["TNKS"], "inhibited_by": ["BTRC", "XAV939"]}),
        ("axin1=None", r"rows \['b', 'd'\] do is turn it"))],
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
       "EGFR(Y5='p', loc='cytoplasm') @ k*amount(enz)", (), f"rows {left} only use one thing up")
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
    *[(("a: CYCS binds APAF1", "b: APAF1 binds CASP9", f"c: {row}", "d: CASP9 -> CASP9X by CASP8",
        *more), f"CASP9() >> CASP9X() @ k*amount(subj_3)/(1+{by}amount(subj_2))", (), verdict)
      for row, more, by, verdict in (
        ("XIAP decreases CASP9{!APAF1{!CYCS}}", (), "amount(members_0_0)*amount(members_0_1)*",
         {"activated_by": ["CASP8"], "inhibited_by": ["CYCS", "XIAP"], "modulated_by": ["APAF1"]}),
        ("CASP9{!APAF1{!CYCS}} -> WASTE by XIAP", ("y: CYCS is produced", "z: APAF1 is produced"),
         "", {"activated_by": ["CASP8"], "inhibited_by": ["XIAP"]}))],
    # Made inactive, a molecule is asked after as any other; left so, of what was there, it is not.
    *[(("a: MMP14P -> MMP14{activity:off} + PROPEP by FURIN", f"d: {row}"),
       "MMP14P() >> MMP14(activity='inactive') + PROPEP() @ k*amount(subj_0)/(1+amount(subj_1))",
       (), {"activated_by": ["FURIN"], "inhibited_by": [by]}) for row, by in (
        ("CTSB decreases MMP14{activity:off}", "CTSB"), ("PLG activates MMP14", "PLG"))],
]]


_CIS = ("a: VAMP2 + STX1A + VES -> CIS + FUSED", "b: CIS + ATP -> VAMP2 + STX1A + ADP by NSF")
_LDH_ALD = ("l: PYR + NADH -> LAC + NAD by LDH", "m: ALA + NAD -> PYR + NADH + NH4 by ALD")
_NRF2 = ("r0: KEAP1 binds NFE2L2", "r1: KEAP1 -> KOX by ROS",
         "r2: NFE2L2{~KEAP1} moves from cytoplasm to nucleus")
_NRF2_LAW = ("NFE2L2(loc='cytoplasm') >> NFE2L2(loc='nucleus') @ k*(1+amount(subj_1))"
             "/(1+amount(subj_3))/(1+amount(members_0_0))*amount(obj_from_0_3)")
_NS5B = ("a: DNA -> RNA by POLR2A", "b: NS5B + RNA -> RC", "c: RC -> NS5B + RNA + RNA")
_IKBA = ("a: NFKB + IKBA -> NI", "b: NI -> NFKB + IKBAP by IKBKB", "c: IKBAP -> IKBUB by BTRC",
         "d: IKBUB -> IKBAP by USP15")


_CORPUS += [(*case[:3], (), case[3], False) for case in [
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
    # Nor where a row takes only that, or it is made of nothing.
    (("c: S -> I", "b: I -> P by U", "a: I is degraded"),
     "S() >> P() @ k*amount(subj)*amount(obj_from_1)", (),
     r"reads I, .* follows from its rows \['c'\], which make it, and \['b', 'a'\], which"),
    (("c: I is produced", "b: I -> P by U", "a: I is degraded"),
     "None >> P() @ k*amount(subj)*amount(obj_from)", (),
     r"reads I, .* follows from its rows \['c'\], which make it, and \['b', 'a'\], which"),
    *[(("a: K -> B", "b: B -> E + K{pS1}", "c: E phosphorylates A at S1"),
       f"A(S1='u') >> A(S1='p') @ k*amount({x})", (), verdict) for x, verdict in (
        ("obj_from_0", {"activated_by": ["K"]}), ("obj_to_0", r"B there is, .*rows \['a'\]"))],
    # An enzyme given back is told by its whole round, spelt in one row or two.
    (_NS5B, "DNA() >> RNA() @ k*amount(subj)*(1+amount(obj_from_0_1))", (),
     {"activated_by": ["POLR2A", "NS5B"]}),
    (("a: DNA -> RNA by POLR2A", "b: RNA -> RNA + RNA by NS5B"),
     "DNA() >> RNA() @ k*amount(subj_0)*(1+amount(subj_1))", (),
     {"activated_by": ["POLR2A", "NS5B"]}),
    # Not a complex whose NFE2L2 its round uses up, and another row sets free.
    ((*_NRF2, "r3: KEAP1{!NFE2L2} -> KEAP1{~NFE2L2} + G2 by DIS", "z: KEAP1 is produced"),
     "NFE2L2(loc='cytoplasm') >> NFE2L2(loc='nucleus') @ k*(1+amount(subj_1))/(1+amount(subj_3))",
     ("n: KEAP1 binds NFE2L2", "v: KEAP1 is produced"),
     {"activated_by": ["ROS"], "inhibited_by": ["DIS"]}),
    # A molecule made new is as its row makes it, by one of itself too.
    *[(("x: D inhibits A", "z: C -> A by A"), f"C() >> A({state}) @ k/(1+amount(subj_0))", (),
       {"inhibited_by": ["D"]}) for state in ("", "activity='active'")],
    (("x: D inhibits A", "z: C -> A by A"), "C() >> A(activity='inactive') @ k*amount(subj_0)", (),
     {"modulated_by": ["D"]}),
    # So is a row making what the reaction takes out of what it makes.
    *[(rows, f"S() >> P() @ k{rate}", (), f"takes `S`, which row '{by}' makes: .* or bind it apart")
      for rows, rate, by in (
        (("a: S -> P by E", "b: P -> P + S by F"), "*amount(subj_0)/(1+amount(subj_1))", "b"),
        (("a: S -> P by E", "b: F + P -> FP", "c: FP -> F + P + S"),
         "*amount(subj)/(1+amount(obj_from_0_1))", "c"))],
    # A row leading only to a by-product is told by that.
    (_IKBA[:3], "NI() >> NFKB() + IKBAP() @ k*amount(subj_1)/(1+amount(subj_2))"
     "/(1+amount(obj_from_1_0))", (),
     {"activated_by": ["IKBKB"], "inhibited_by": ["BTRC"], "modulated_by": ["IKBA"]}),
    # A control row its reaction needs is a step, its subject read or not.
    *[(("a: RAC1{gtpbound:off} + ARHGDIA -> RACGDI", f"g: {row}"),
       f"RAC1(gtpbound='active') + ARHGDIA() >> RACGDI() @ k{read}", ("v: VAV1 is a GEF for RAC1",),
       kinds)
      for row, role in (("ARHGAP1 is a GAP for RAC1", "gap"), (
          "RAC1{gtpbound:on} -> RAC1{gtpbound:off} by ARHGAP1", "subj"))
      for read, kinds in (("", {}), (f"*amount({role})", {"activated_by": ["ARHGAP1"]}))],
]]


_VEV = ("a: S -> P by EV", "c: E + V -> EV")
_VEB = ("a: S -> P by E{!V}", "c: V binds E")
_GOL = ("a: FBP -> DHAP + G3P by ALDOA", "b: DHAP -> GOLP by GPD1", "c: GOLP -> DHAP by GPD2")


_CORPUS += [(*case[:3], (), case[3], False) for case in [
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
     {"modulated_by": ["J"]}),
    # A row only giving a molecule back, whatever it spends, makes none of it anew.
    *[((*rows, *more), f"S() >> P() @ k*amount({v}", (),
       {"activated_by": ["V"], "inhibited_by": [n]}) for rows, *more, v, n in (
        (_VEV, "e: N + EV -> V", "obj_from_1_1)/(1+amount(obj_from_0_2))", "N"),
        (_VEV, "e: N + EV -> W + V", "obj_from_1_1)/(1+amount(obj_from_0_2))", "N"),
        (_VEB, "e: N + E{!V} -> V", "y: TF increases N", "z: E is produced",
         "members_0_1)/(1+amount(subj_3))", "TF"))],
    # And its own input is read, whatever goes round.
    *[((*_VEV, last), "S() >> P() @ k*amount(obj_from_1_1)", (),
       r"row 'e' .*: N, an input of it, is read nowhere") for last in (
        "e: N + EV -> W + V", "e: EV -> W + V by N")],
    # A path stands for no drain it reaches by another of the same.
    *[((*rows, *last), f"S() >> P() @ k*amount({v})/(1+amount({n}))", (),
       r"row 'd' .*: M, an input of it, is read nowhere") for rows, last, v, n in (
        (_VEV, ("d: EV -> W0 + E by M", "e: EV -> W1 by N"), "obj_from_1_1", "subj_3"),
        (_VEB, ("d: M decreases E", "e: N + E{!V} -> V", "y: TF increases N", "z: E is produced"),
         "members_0_1", "subj_4"))],
    # Nor one through the product for what copies that.
    *[(("a: S -> P by E", b, "g: P -> P + P by G"),
       "S() >> P() @ k*amount(subj_0)/(1+amount(subj_1))", (), verdict) for b, verdict in (
        ("b: P -> S by F", "takes `S`, which row 'b' makes"),
        ("b: P -> W by F", "row 'g' .*: G, an input of it, is read nowhere"))],
    # A row making the product, beside one taking it back, makes what the reaction takes.
    *[((f"a: {s} -> {p} by E", f"b: {p} -> {s} by F", f"j: J increases {p}"),
       f"{s}() >> {p}() @ k*amount(subj_0)/(1+amount(subj_1))*(1+amount(subj_2))", (),
       f"takes `{s}`, which row 'b' makes: bind it apart")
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
    # A row copying one of several products alone, by a round of its own or not, drives nothing.
    *[(("a: DNA + NTP -> RNA + PPI by POLR2A", *rows),
       f"DNA() + NTP() >> RNA() + PPI() @ k*(1+amount({n}))", (), "more of what rows "
       + re.escape(str([x[0] for x in rows]))) for rows, n in (
        (("b: RNA -> RNA + RNA by NS5B",), "subj_1"),
        (("b: NS5B + RNA -> RC", "c: RC -> NS5B + RNA + RNA"), "obj_from_0_1"),
        (("b: NS5B + RNA -> RC", "c: RC -> NS5B + RNA + RNA", "d: RC -> NS5B + RNA"),
         "obj_from_0_1"))],
    # One making them all does, as does a drain of one, or what one alone turns against it.
    *[(("a: S -> P + Q by K", *rows), f"S() >> P() + Q() @ k*{rate}", (), verdict)
      for rows, rate, verdict in (
        (("b: P + Q -> P + Q + P + Q by J",), "(1+amount(subj_1))", {"activated_by": ["J"]}),
        (("f: F decreases P",), "1/(1+amount(subj_1))", {"inhibited_by": ["F"]}),
        (("f: P -> W by F", "g: W -> P by G"), "(1+amount(subj_2))/(1+amount(subj_1))",
         r"has nothing in common with row 'f' and 'g' but what it makes"))],
    # A way back on one product, whatever uses up the other.
    *[((*_GOL, *rows), f"FBP() >> GOLP() + G3P() @ k/(1+amount(subj_2)){rate}", (), verdict)
      for rows, rate, verdict in (
        ((), "", {"inhibited_by": ["GPD2"]}),
        (("d: G3P -> BPG by GAPDH",), "/(1+amount(subj_3))", {"inhibited_by": ["GPD2", "GAPDH"]}),
        (("d: GAPDH decreases G3P",), "/(1+amount(subj_3))", {"inhibited_by": ["GPD2", "GAPDH"]}),
        (("d: J increases DHAP",), "*(1+amount(subj_3))",
         {"inhibited_by": ["GPD2"], "activated_by": ["J"]}))],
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
    # A rate reading that makes them add nothing to it.
    *[(("a: SKP2 + CKS1 -> SC", *made), f"SKP2() >> SC() @ k*{rate}amount(obj_from_1_0)", (),
       rf"CKS1 there is{said}") for made, rate, said in (
        (("b: E2F1 increases CKS1",), "", r" follows from its rows \['b'\]"),
        (("b: E2F1 increases CKS1",), "amount(subj_1)*", r" follows from its rows \['b'\]"),
        (("b: E2F1 + PROM -> EP", "c: EP -> E2F1 + PROM + CKS1"), "amount(obj_from_0_1)*",
         r", which its rate reads, rows \[.* change nothing"))],
    (("t: TF increases S", "a: S -> I by K", "b: I -> P by E"),
     "None >> P() @ k*amount(obj_from_2)", (),
     r"given how much I there is, which its rate reads, rows \['t', 'a'\] change nothing"),
    # A row making what the reaction takes is no other way to it, for the ADP both make.
    (("a: GLC + ATP -> G6P + ADP by HK1", "b: G6P -> F6P by GPI", "c: F6P + ATP -> FBP + ADP by "
      "PFKL"), "F6P() + ATP() >> FBP() + ADP() @ k*amount(subj_0)*amount(subj_1)*amount(subj_2)",
     (), "takes `F6P`, which row 'b' makes"),
    # What the reaction is made through and a row beside gives back is no other source of it.
    (("a: A + NAD -> D + NADH by G", "b: A + ATP -> B + ADP by F", "c: D + ADP -> A + ATP by H",
      "d: C + ADP -> A + ATP by E"),
     "C() >> B() @ k*amount(subj_1)*amount(subj_3)*(1+amount(subj_2))/(1+amount(subj_0))", (),
     {"activated_by": ["F", "H", "E"], "modulated_by": ["G"]}),
    # A row making more of the product than it takes drives it; one with another to go on, that may
    # be too slow to, does either.
    *[(("a: NAIVE -> TEFF by APC", *back),
       f"NAIVE() >> TEFF() @ k*amount(subj_0)*(1+amount({it}))", (),
       {"activated_by": ["APC", *up], "modulated_by": both}) for it, up, both, *back in (
            ("subj_1", ["IL2"], [], "b: TEFF -> TEFF + TEFF by IL2"),
            ("subj_1", [], ["IL2"], "b: TEFF -> TMIT by IL2", "c: TMIT -> TEFF + TEFF"),
            ("obj_from_0_1", ["IL2"], [], "b: IL2 + TEFF -> TMIT",
             "c: TMIT -> IL2 + TEFF + TEFF"))],
    (("a: S -> M by A", "b: M -> P by B", "c: M -> Y by J", "d: Y -> P + M"),
     "S() >> P() @ k*amount(subj_0)*amount(subj_1)*(1+amount(subj_2))", (),
     {"activated_by": ["A"], "modulated_by": ["B", "J"]}),
    # The first row of another way does both, but making itself what the one beside it does.
    *[(("a: NFKB + IKBA -> NI", "b: NI -> NFKB + IKBAP by IKBKB", "c: IKBAP -> IKBUB by BTRC", *by),
       "NI() >> NFKB() + IKBUB() @ k*amount(subj_1)*amount(subj_2)*(1+amount(subj_3))"
       "/(1+amount(obj_from_1_0))", (),
       {"activated_by": ["IKBKB", "BTRC", *of[0]], "modulated_by": ["IKBA", *of[1]]})
      for by, of in (
           (["d: IKBAP + ATP -> IKBUB + ADP by CUL3"], (["CUL3"], [])),
           (["d: IKBAP + ATP -> Y by CUL3", "e: Y -> IKBUB + ADP"], ([], ["CUL3"])))],
    # An input making an enzyme that rows beside hold and give back acts as it does.
    (("a: DNA -> RNA by POLR2A", "b: NS5B + RNA -> RC", "c: RC -> NS5B + RNA + RNA",
      "x: X increases NS5B",
      "z: NS5B is degraded"), "DNA() >> RNA() @ k*amount(subj_0)*(1+amount(subj_3))", (),
     {"activated_by": ["POLR2A", "X"]}),
    # How often a catalyst turns is not known however many rows it is written in.
    *[(("a: AKT phosphorylates GSK3B at S9", *by, "c: Y -> GSK3B{-pS9}",
        "z: GSK3B{-pS9} phosphorylates GYS1 at S641"),
       f"GYS1(S641='u') >> GYS1(S641='p') @ {_HUMP}{read}", (),
       {"modulated_by": ["AKT"], **more}) for read, more, *by in (
           ("", {}, "b: X -> Y by GSK3B{pS9}"), ("*(1+amount(obj_from_0_1))", {
               "activated_by": ["X"]}, "b: X + GSK3B{pS9} -> CX", "b2: CX -> Y + GSK3B{pS9}"))],
    # Using up a product and driving a step by another row does both (beside a pool of TAG too).
    *[(("a: PIP2 -> DAG + IP3 by PLCG1", "b: DAG -> PA by DGKA", "e: PA -> LPA by PLA2G4A",
        "f: PLA2G4A activates PLCG1", *by),
       f"PIP2() >> PA() + IP3() @ k*amount(subj_0)*amount(subj_1)/(1+amount(subj_2)){rest}", (),
       {"activated_by": ["PLCG1", "DGKA"], "modulated_by": ["PLA2G4A"]}) for rest, *by in (
           ("",), ("/(1+amount(subj_4))*(1+amount(subj_5))", "c: DAG -> TAG by DGAT1",
                   "d: TAG -> DAG by PNPLA2"))],
    # A row only making up for what was used up before it is run on by none (c, for d's G1P).
    (("a: GLC -> G6P by HK1", "b: G6P -> F6P by GPI", "c: G6P -> G1P by PGM1",
      "d: G1P -> G6P by PGM2", "f: G1P + GPI -> GPIX", "x: INS increases PGM2",
      "z: PGM2 is degraded"),
     "GLC() >> F6P() @ k*amount(subj_0)*amount(subj_1)/(1+amount(subj_2))*(1+amount(subj_5))", (),
     {"activated_by": ["HK1", "GPI", "INS"], "inhibited_by": ["PGM1"]}),
    # One bringing back what a loop passed still tells of the product it uses up (c, of J and P).
    (("a: S -> P by E", "c: P -> J by F", "d: J -> K by G", "e: J decreases F", "z: F is produced"),
     "S() >> P() @ k*amount(subj_0)/(1+amount(subj_2))", (),
     {"activated_by": ["E"], "inhibited_by": ["G"]}),
    # A partner the scheme does not write is none of what it takes: what makes it drives.
    (("a: PIP2 -> PIP3 by PIK3CA", "b: PIP3 binds AKT1",
      "p: PDPK1 phosphorylates AKT1{!PIP3} at T308"),
     "AKT1(T308='u') >> AKT1(T308='p') @ k*amount(subj)*amount(enz)", (),
     {"activated_by": ["PIK3CA", "PDPK1"]}),
    *[((*by, "b: L{pS1} binds R", "r: E phosphorylates R{!L} at Y1"),
       f"R(Y1='u') >> R(Y1='p') @ k*amount(enz_{len(by) + 1}){rate}", (), verdict)
      for by, rate, verdict in (
          (["g: X phosphorylates L at S1"], "*amount(enz_0)", {"activated_by": ["X", "E"]}),
          (["g: X phosphorylates L at S1", "p: Y dephosphorylates L at S1"],
           "*amount(enz_0)/(1+amount(enz_1))",
           {"activated_by": ["X", "E"], "inhibited_by": ["Y"]}))],
    # Two partners the model gives one site.
    (("a: ERK binds R", "c: R{!ERK, !Erk} -> P"), "R() >> P() @ k", (),
     "asked bound to ERK and Erk at once"),
    # What a refusal says to write leaves open what the scheme does, and changes something.
    (("r0: C phosphorylates B at S1", "r1: B{pS1} decreases B"),
     "B() + B() >> None @ k*amount(enz)", (), "several turns of its rows: write `B -> nothing`"),
    (("r0: MEK phosphorylates ERK at T185", "r1: MKP3 + ERK{pT185} -> MKP3ERK",
      "r2: MKP3ERK -> MKP3 + ERK{-pT185}", "r3: ERK{pT185} moves from cytoplasm to nucleus"),
     "ERK(T185='p', loc='nucleus') >> ERK(T185='u', loc='cytoplasm') @ k", (),
     r"takes `ERK\{pT185\}`, which row 'r0' makes: bind it apart"),
    # The reactions a refusal names are each one the rows do, none another two of them.
    (("t: DHAP -> GAP by TPI1", "g: GAP -> PG3 by GAPDH", "f: FBP -> DHAP + GAP by ALDOA",
      "l: GAP -> GLYA by ALDH"), "FBP() >> PG3() + GLYA() @ k*amount(subj_2)", (),
     "write one of `FBP -> 2 PG3` and `FBP -> 2 GLYA`"),
    (("a: M2 -> M0", "b: M2 + M2 -> M3", "c: M1 -> M2 + M2 + M4", "d: M4 -> M2"),
     "M4() >> M0() @ k", (), "write that row a step of it, `M1 -> 3 M0`"),
    (("b: ACCOA -> MALCOA by ACACA", "a: ACCOA + MALCOA -> FA by FASN"),
     "ACCOA() + ACCOA() >> FA() + MALCOA() @ k*amount(subj_0)*amount(subj_1)", (),
     "the nearest they come is `2 ACCOA -> FA`"),
    # A by-product tells of an input only where nothing it does leads to more.
    (("a: NFKB + IKBA -> NI", "b: NI -> NFKB + IKBAP by IKBKB", "c: IKBAP -> IKBUB by BTRC",
      "d: IKBUB -> IKBAP by X", "e: X inhibits IKBKB"),
     "NI() >> NFKB() + IKBAP() @ k*amount(subj_1)/(1+amount(obj_from_1_0))/(1+amount(subj_2))"
     "/(1+amount(subj_3))", (),
     {"activated_by": ["IKBKB"], "inhibited_by": ["BTRC"], "modulated_by": ["IKBA", "X"]}),
    # And what a loop starts with, that the reaction's own makes, is none of what is there.
    (("a: HSP90 binds NR3C1", "b: NR3C1{~HSP90} binds CORT", "c: HSP90 -> HX by HH",
      "d: MDM2 decreases NR3C1", "z: HSP90 is produced"), "NR3C1(cort=None) + CORT(nr3c1=None) >> "
     "CORT(nr3c1=1) % NR3C1(cort=1) @ k*(1+amount(subj_2))/(1+amount(subj_3))", (),
     {"activated_by": ["HH"], "inhibited_by": ["MDM2"]}),
    # Of two products, what one is made by need not be what the other is.
    (("a: S + NAD -> I + NADH by K", "b: I -> P by J", "c: Q + NADH -> R + NAD by N",
      "d: NADH -> NAD by TT"),
     "S() + Q() >> P() + R() @ k*amount(subj_0)*amount(subj_2)/(1+amount(subj_3))", (),
     {"activated_by": ["K", "N"], "modulated_by": ["TT"]}),
    # The substrate, bound as it acts, is the substrate.
    (("d: STAT3{!RAF1} inhibits AKT1", "e: STAT3 -> SY by AKT1"),
     "obj_from() >> obj_to() @ k*amount(subj_1)/(1+amount(subj_0))", ("z: STAT3 binds RAF1",),
     {"activated_by": ["AKT1"], "inhibited_by": ["STAT3"]}),
    # What may run away is signed as it is wherever it settles: SOS1 lets less EGFR be turned on.
    (("a: SOS1 dephosphorylates STAT3 at Y7", "b: SHC1{!STAT3} activates EGFR",
      "c: EGFR phosphorylates STAT3 at Y7", "d: STAT3{pY7} binds SHC1"),
     "STAT3(Y7='u') >> STAT3(Y7='p') @ k*amount(enz_2)/(1+amount(enz_0))"
     "*(1+amount(members_1_3))", (),
     {"activated_by": ["EGFR", "SHC1"], "inhibited_by": ["SOS1"]}),
    # E2 only uses up the A that makes more of itself, E1 makes B of it.
    (("d: D + A -> A + A by E0", "e: C + A -> B by E1", "f: A + C -> S by E2"),
     "C() + D() >> B() @ k*amount(subj_0)*amount(subj_1)/(1+amount(subj_2))", (),
     {"activated_by": ["E0"], "modulated_by": ["E1"], "inhibited_by": ["E2"]}),
    (("a: CLP + PRE -> CP", "d: CP -> CLP + PLUS + MINUS", "b: MINUS -> MINUS + PLUS by POLA",
      "c: MINUS -> MINUS + MINUS by POLB", "x: X increases CLP", "z: CLP is degraded"),
     "PRE() >> PLUS() + MINUS() @ k*amount(subj_4)*(1+amount(subj_2))*(1+amount(subj_3))", (),
     {"activated_by": ["POLA", "POLB", "X"]}),
    *[(("a: S -> M by E1", "b: M + A -> P + B by E2", *rows),
       f"S() + A() >> P() + B() @ k*(1+amount({f}))", (), {"activated_by": ["F"]}) for rows, f in (
        (("c: B -> B + M by F",), "subj_2"),
        (("c: F + B -> C", "d: C -> F + B + M"), "obj_from_0_2"))],
]]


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
_CKB, _CKM = "b: CRE + ATP -> PCR + ADP by CKB", "c: PCR + ADP -> CRE + ATP by CKM"
_CLP = ("a: PRE -> PLUS + MINUS by CLP", "b: PLUS + MINUS -> DS by HYB")


_CORPUS += [(*case[:3], (), case[3], False) for case in [
    # A complex taken apart again changes nothing its round says: HK1 spends PFKL's ATP.
    *[((_PFK, *rows), f"{_PFK_LAW}/(1+amount({read}))", (),
       {"activated_by": ["PFKL"], "inhibited_by": ["HK1"]}) for rows, read in (
        (("h: GLC + ATP -> G6P + ADP by HK1",), "subj_1"), (_HK, "obj_from_0_1"),
        ((*_HK, "j: HGA -> HK1 + GLC + ATP"), "obj_from_0_1"),
        (("h: HK1 + GLC -> HG", "i: HG + ATP -> HGA", "l: HGA -> HK1 + G6P + ADP",
          "m: HG -> HK1 + GLC", "n: HGA -> HG + ATP"), "obj_from_0_1"))],
    *[((_PFK, *rows), f"{_PFK_LAW}*(1+amount({read}))", (), "takes `F6P`, which row") for rows, read
      in ((("h: FRUCTOSE + ATP -> F6P + ADP by HK1",), "subj_1"), *(
          (("h: HK1 + FRUCTOSE + ATP -> HFA", "i: HFA -> HK1 + F6P + ADP", *more), "obj_from_0_1")
          for more in ((), ("j: HFA -> HK1 + FRUCTOSE + ATP",))))],
    # A source of one of two products of nothing is another reaction, as a round too.
    *[((*_ALDO, *rows), f"{_ALDO_LAW}/(1+amount({read}))", (),
       "has nothing in common with row 'c' .*but what it makes, made there by another reaction")
      for rows, read in (
        (("c: T increases G3P",), "subj_2"),
        (("c: T + D -> TD", "d: TD -> T + D + G3P"), "obj_from_0_2"),
        (("c: T + D -> TD", "d: TD -> T + D + G3P", "e: TD -> T + D"), "obj_from_0_2"))],
    # One of what a step takes drives it, whatever drains that, unless a drain uses up both products
    # (LIPID's), too much of one leaving less of the other.
    *[((*_TRI, *rows), f"FBP() >> GOLP() + BPG() @ k*amount(subj_0){rate}", (), verdict)
      for rows, rate, verdict in (
        *[((*drain, "j: IL6 increases G3P"), "/(1+amount(subj_3))" * len(drain)
           + f"*(1+amount(subj_{3 + len(drain)}))",
           {"activated_by": ["ALDOA", "IL6"], "inhibited_by": ["PGP"] * len(drain)})
          for drain in ((), ("f: G3P -> GLYC by PGP",))],
        (("j: IL6 increases FBPX", "l: FBPX activates ALDOA", "z: FBPX is degraded"),
         "*(1+amount(subj_3))",
         {"activated_by": ["ALDOA", "IL6"]}),
        (("w: GOLP + BPG -> LIPID by X", "j: IL6 increases G3P"),
         "/(1+amount(subj_3))*(1+amount(subj_4))",
         {"modulated_by": ["ALDOA", "IL6"], "inhibited_by": ["X"]}),
        (("f: G3P -> GLYC by PGP", "g: GOLP -> DHAP by GPD2"),
         "/(1+amount(subj_3))/(1+amount(subj_4))",
         {"activated_by": ["ALDOA"], "inhibited_by": ["PGP", "GPD2"]}))],
    *[(("a: PRE -> PLUS + MINUS by CLP", "b: MINUS -> MINUS + PLUS by POLA", *rows),
       f"PRE() >> PLUS() + MINUS() @ k*amount(subj_0)*(1+amount(subj_1))*(1+amount({read}))", (),
       {"activated_by": ["CLP", "POLA", "POLB"]}) for rows, read in (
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
       {"inhibited_by": ["USP15", *names], "modulated_by": ["IKBA"]}) for rows, rate, names in (
        ((), "", ()), (("e: PSMD4 decreases IKBUB",), "/(1+amount(subj_3))", ("PSMD4",)))],
    (("a: PIP2 -> DAG + IP3 by PLCG1", "b: DAG -> PA by DGKA", "c: IP3 -> IP2 by INPP5A",
      "d: PA -> DAG by PLPP1", "e: IP3 -> IP4 by ITPKA"),
     "PIP2() >> PA() + IP2() @ k/(1+amount(subj_3))/(1+amount(subj_4))", (),
     {"inhibited_by": ["PLPP1", "ITPKA"]}),
    # Using up a by-product works against it, unless that spares the other product from a row using
    # up both (BTRC, for CUL3's), and what acts on it does as it does.
    *[(("a: NI -> NFKB + IKBAP by IKBKB", "b: NFKB + IKBA -> NI", "c: IKBAP -> IKBUB by BTRC",
        "d: NFKB + IKBAP -> NX by CUL3", *rows), "NI() >> NFKB() + IKBAP() "
       f"@ k/(1+amount(obj_from_1_1)){rate}", (),
       {"modulated_by": ["IKBA", name], "inhibited_by": ["CUL3"]}) for rows, rate, name in (
        ((), "/(1+amount(subj_2))/(1+amount(subj_3))", "BTRC"),
        (("k: K activates BTRC",), "/(1+amount(subj_3))/(1+amount(subj_4))", "K"))],
    # GG binds what every other row takes bound or free.
    (("a: AKT1 phosphorylates FOXO3 at T32", "b: SGK1 phosphorylates FOXO3{pT32} at S253",
      "s: CDK2 phosphorylates FOXO3{pT32, pS253} at S315",
      "c: PPP1CA dephosphorylates FOXO3{pS253} at T32", "d: FOXO3{-pT32} binds GG",
      "e: MARKK phosphorylates FOXO3 at S9"),
     "FOXO3(S253='u', S315='u', S9='u', T32='u') >> FOXO3(S253='p', S315='p', S9='u', T32='p')"
     " @ k*amount(enz_0)/(1+amount(enz_3))/(1+amount(enz_5))/(1+amount(members_1_4))", (),
     r"more of what rows \['d'\]"),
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
        "d: DHAP inhibits ALDOA"),
       f"FBP() >> DHAP() + G3P() @ k/(1+amount(obj_from_0_1)){rate}", (), verdict)
      for rows in ((), ("e: JP -> J + DHAP",)) for rate, verdict in (
        ("", {"inhibited_by": ["J"]}), (f"/(1+amount(subj_{3 + len(rows)}))",
         "given how much J and DHAP there is, .* change nothing else"))],
    # Nor is it a round where its other rows do as much without it, bound or free alike.
    *[(("p: PARP1 -> CPARP by CASP3{~XIAP}", "x: XIAP binds CASP3", f"b: {held} binds DEC", row,
        "z: XIAP is produced"), f"PARP1() >> CPARP() @ k*amount(subj_0){rate}"
       "*(1+amount(members_1_2))", (), r"more of what rows \['b'\]")
      for held in ("XIAP", "XIAP{~CASP3}") for row, rate in (
        ("m: XIAP -> XC by HTRA2", "*(1+amount(subj_3))"),
        ("m: HTRA2 decreases XIAP", "*(1+amount(subj_3))"), ("m: XIAP is degraded", ""))],
    (("p: BAX{~BCL2} + BAX{~BCL2} -> BAX2", "x: BCL2 binds BAX", "d: BCL2 binds BAD",
      "r: BAD{!BCL2} -> BAD + BCL2 by AKT1", "h: BAX -> GX by HH"),
     "BAX() + BAX() >> BAX2() @ k/(1+amount(members_0_1))/(1+amount(members_1_2))"
     "/(1+amount(subj_3))/(1+amount(subj_4))", (), r"more of what rows \['d', 'r'\]"),
    # A row is told with those taking on what it makes, itself and on the way, but where only these
    # bring back what the other way needs: that tells both.
    *[((*_ACS, *rows), f"{_ACS_LAW}{rate}", (), {"activated_by": ["POXB", "ACSS2", *names[0]],
                                                "inhibited_by": names[1], "modulated_by": names[2]})
      for rows, rate, names in (
        (("c: ACETATE + ATP -> ACCOA + ADP by ACKA",), "*(1+amount(subj_2))", (["ACKA"], [], [])),
        ((_ACKA, "d: ACP -> ACCOA by PTA"), "*(1+amount(subj_2))*(1+amount(subj_3))",
         (["PTA"], [], ["ACKA"])),
        ((_ACKA, "d: ACP -> ACCOA by PTA", "e: SRC activates ACKA"),
         "*(1+amount(subj_2))*(1+amount(subj_3))*(1+amount(subj_4))",
         (["PTA"], [], ["ACKA", "SRC"])),
        ((_ACKA, "d: ACP -> ACY by H", "e: ACY -> ACCOA by PTA"),
         "*(1+amount(subj_2))*(1+amount(subj_3))*(1+amount(subj_4))",
         (["H", "PTA"], [], ["ACKA"])),
        # In one row or two.
        (("c: ACKA + ACETATE -> AA", "e: AA + ATP -> ACKA + ACP + ADP", "d: ACP -> ACCOA by PTA"),
         "*(1+amount(obj_from_0_2))*(1+amount(subj_4))", (["PTA"], [], ["ACKA"])),
        (("c: ACETATE + N -> ACP", "d: ACP -> ACCOA by PTA"),
         "*(1+amount(obj_from_1_2))*(1+amount(subj_3))", (["PTA"], [], ["N"])),
        (("c: ACETATE + N -> ACP", "d: ACP -> ACCOA by PTA", "e: W -> N by Z"),
         "*(1+amount(subj_3))*(1+amount(subj_4))", (["PTA"], [], ["Z"])),
        ((_ACKA, "d: ACP -> ACCOA by PTA", "e: ACP -> W by H"),
         "*(1+amount(subj_2))*(1+amount(subj_3))/(1+amount(subj_4))", (["PTA"], ["H"], ["ACKA"])))],
    # Giving back what rows beside made it of is no gain by what a molecule does elsewhere; what
    # the product turns into, holding back the enzyme and handed back, does both.
    *[((_PKM, *rows),
       f"PEP() + ADP() >> PYR() + ATP() @ k*amount(subj_0)/(1+amount(subj_1)){rate}", (),
       {"activated_by": ["PKM", *names[0]], "inhibited_by": names[1], "modulated_by": names[2]})
      for rows, rate, names in (
        ((_GPT, "c: ALA -> PYR by GPT2", "i: ALA inhibits PKM"),
         "*(1+amount(subj_2))/(1+amount(subj_3))", (["GPT2"], ["GPT"], ["ALA"])),
        ((_GPT, "c: ALA -> ALB by GPT2", "d: ALB -> PYR by GPT3", "i: ALA inhibits PKM"),
         "*(1+amount(subj_2))*(1+amount(subj_3))/(1+amount(subj_4))",
         (["GPT2", "GPT3"], ["GPT"], ["ALA"])),
        ((_GPT, "c: ALA -> PYR by GPT2", "i: ALA activates PKM"),
         "*(1+amount(subj_2))*(1+amount(subj_3))", (["ALA", "GPT2"], ["GPT"], [])),
        (("b: PYR + NADH -> LAC + NAD by LDHA", "c: LAC -> PYR by LDHB", "i: LAC inhibits PKM"),
         "*(1+amount(subj_2))/(1+amount(subj_3))", (["LDHB"], ["LDHA"], ["LAC"])))],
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
    # So does what copies itself on the way.
    (("b: RNA -> RNA + RNA by NS5B", "a: CORE + RNA -> VIRION"),
     "CORE() >> VIRION() @ k*amount(subj)*amount(obj_from_0)", (),
     r"reads RNA, and how much RNA there is follows from its rows \['b'\], .* \['a'\]"),
]]


_PTA, _ACK_BACK = "d: ACP -> ACCOA by PTA", "r: ACP + ADP -> ACETATE + ATP"
_G6PS = ("a: GLC -> G6P by GLK", "c: PEP -> HPRP by PTSI", "d: HPRP + GLC -> G6P by PTSG")
_CIT = ("a: OAA + ACCOA -> CIT by CS", "b: CIT -> SUC + GLX by ACEA",
        "c: GLX + ACCOA -> MAL by GLCB", "d: MAL -> OAA by MDH1", "e: SUC -> OAA by SDHA")
_MOVE = ("a: PTPN11 deacetylates S at K9", "b: S{-acK9} moves from cytoplasm to nucleus")


_CORPUS += [(*case[:3], (), case[3], False) for case in [
    # What a row's own reversal takes back is still handed on, whatever acts on it.
    *[((*_ACS, _ACKA, _PTA, _ACK_BACK, *rows), f"{_ACS_LAW}*(1+amount(subj_2))*(1+amount(subj_3))"
       f"*(1+amount({read}))", (), {"activated_by": ["POXB", "ACSS2", "PTA"],
                                    "modulated_by": ["ACKA", name]})
      for rows, read, name in (((), "obj_from_1_2", "ATP"),
                               (("s: SRC activates ACKA",), "subj_5", "SRC"))],
    ((*_ACS, "c: ACKA + ACETATE + ATP -> AA", "e: AA -> ACKA + ACCOA + ADP",
      "r: AA -> ACKA + ACETATE + ATP"),
     f"{_ACS_LAW}*(1+amount(obj_from_0_2))*(1+amount(obj_from_2_2))", (),
     {"activated_by": ["POXB", "ACSS2", "ACKA", "ATP"]}),
    # On every way what it makes is taken on.
    ((*_ACS, _ACKA, _PTA, "f: ACP -> ACCOA by EUTD", "k: K activates ACKA"),
     f"{_ACS_LAW}*(1+amount(subj_2))*(1+amount(subj_3))*(1+amount(subj_4))*(1+amount(subj_5))", (),
     {"activated_by": ["POXB", "ACSS2", "PTA", "EUTD"], "modulated_by": ["ACKA", "K"]}),
    ((*_ACS, _ACKA, "d: ACP + COA -> ACCOA + PI by PTA", "f: ACCOA + OAA -> CIT + COA by CS"),
     f"{_ACS_LAW}*(1+amount(subj_2))*(1+amount(subj_3))/(1+amount(subj_4))", (),
     {"activated_by": ["POXB", "ACSS2", "PTA"], "inhibited_by": ["CS"], "modulated_by": ["ACKA"]}),
    # In two rows as in one: for one thing the reaction takes and against another, or against it.
    (("a: GLYCEROL3P -> DHAP by GPD1", "b: BPG -> G3P by GAPDH", "c: DHAP + G3P -> FBP by ALDOA",
      "d: DHAP -> Y by TPI1", "e: Y -> G3P"), "GLYCEROL3P() + BPG() >> FBP() @ k*amount(subj_0)"
     "*amount(subj_1)*amount(subj_2)*(1+amount(subj_3))", (),
     {"activated_by": ["GPD1", "GAPDH", "ALDOA"], "modulated_by": ["TPI1"]}),
    (("a: F6P + ATP -> FBP + ADP by PFKL", "c: CRE + ATP -> PCR + ADP by CKB",
      "r: PCR + ADP -> CRE + ATP", "d: PCR -> CRN by F"), "F6P() + ATP() >> FBP() + ADP() "
     "@ k*amount(subj_0)/(1+amount(subj_1))/(1+amount(subj_3))", (),
     {"activated_by": ["PFKL"], "modulated_by": ["CKB", "F"]}),
    ((_PKM.replace("PEP + ADP -> PYR + ATP by PKM", "PYR -> LAC by LDHA"), _GPT,
      "c: ALA -> PYR by GPT2", "i: ALA inhibits LDHA"), "PYR() >> LAC() @ k*amount(subj_0)"
     "/(1+amount(subj_1))*(1+amount(subj_2))/(1+amount(subj_3))", (),
     r"given how much ALA there is, which its rate reads, rows \['b', 'c'\] change nothing"),
    # CO2, going round, is given back by the whole round alone.
    (("a: PG2 -> PEP by ENO1", "b: PEP -> PYR by PKM", "c: PYR + CO2 -> OAA by PC",
      "d: OAA -> PEP + CO2 by PCK1"), "PG2() >> PYR() @ k*amount(subj_0)*amount(subj_1)"
     "/(1+amount(subj_2))/(1+amount(subj_3))", (), {"inhibited_by": ["PC", "PCK1"]}),
    # Another way through may start from what the reaction does not take.
    (_G6PS, "GLC() >> G6P() @ k*amount(subj_0)*(1+amount(subj_1))*(1+amount(subj_2))", (),
     {"activated_by": ["GLK", "PTSI", "PTSG"]}),
    (_G6PS, "GLC() >> G6P() @ k*amount(subj_0)*(1+amount(subj_2))", (),
     "row 'c' .*PTSI, an input of it, is read nowhere"),
    # A by-product rows use up alone, or a step makes, does not pile up.
    (("a: FBP -> DHAP + G3P by ALDOA", "b: G3P -> BPG by GAPDH", "t: G3P + NADP -> Y + NADPH "
      "by GAPN", "u: Y -> BPG"), "FBP() >> DHAP() + BPG() @ k*amount(subj_0)*amount(subj_1)"
     "*(1+amount(subj_2))", (), {"activated_by": ["ALDOA", "GAPDH"], "modulated_by": ["GAPN"]}),
    (("a: X + Y -> D by E", "t: D -> X + Z by T", "u: Z -> Y"),
     "X() + Y() >> D() @ k*amount(subj_0)/(1+amount(subj_1))", (),
     {"activated_by": ["E"], "inhibited_by": ["T"]}),
    (("a: S -> M by E", "b: M + A -> P + B by E2", "t: P + A -> Y + B by T", "u: Y -> M"),
     "S() + A() >> P() + B() @ k*amount(subj_0)*amount(subj_1)/(1+amount(subj_2))", (),
     {"activated_by": ["E", "E2"], "inhibited_by": ["T"]}),
    # A way back changing more is one whatever its first half may undo.
    (("a: S -> P by E", "t: P + N1 -> Y + N2 by T", "d: Y -> S", "r: Y + N2 -> P + N1"),
     "S() >> P() @ k*amount(subj_0)/(1+amount(subj_1))", (), "is taken back by row 't' and 'd'"),
    # What acts on a step works as the step does, both ways where that uses up some of the product.
    *[((*_CIT, f"k: K {act} CS"), f"ACCOA() + ACCOA() >> OAA() @ k*amount(subj_0){rate}", (),
       {"modulated_by": ["CS", "K"]}) for act, rate in (
        ("activates", "*(1+amount(subj_5))"), ("inhibits", "/(1+amount(subj_5))"))],
    (("a: S + P -> I by E1", "b: I -> P + P by E2", "k: K activates E1"),
     "S() >> P() @ k*amount(subj_0)*(1+amount(subj_2))", (), {"activated_by": ["E1", "K"]}),
    (("a: GLYCEROL + ATP -> BPG + ADP by GK", "b: BPG + ADP -> PEP + ATP by PGK1",
      "c: PEP + ADP -> PYR + ATP by PKM", "k: K activates GK"),
     "GLYCEROL() + ADP() >> PYR() + ATP() @ k*amount(subj_0)*(1+amount(subj_3))", (),
     {"activated_by": ["GK", "K"]}),
    # A drain of two products, each of a step of its own, tells nothing against what makes both.
    ((*_TRI, "w: GOLP + BPG -> LIPID by X", "k: K activates ALDOA"),
     "FBP() >> GOLP() + BPG() @ k*(1+amount(subj_4))/(1+amount(subj_3))", (),
     {"activated_by": ["K"], "inhibited_by": ["X"]}),
    # An enzyme two rows split is read as one row's is, and what feeds its row stands for it.
    *[(("a: S -> P by F", f"k: K increases {x}", *rows), f"obj_from_0() >> obj_to_0() @ k{rate}",
       (), refusal) for x, rows, rate, refusal in (
        *(("X", rows, "*(1+amount(subj_1))", "nothing in common with row 'k' and 'b'") for rows in (
            ("b: X -> P by E",), ("b: E + X -> EX", "c: EX -> E + P"))),
        *(("N", rows, "/(1+amount(subj_1))", {"inhibited_by": ["K"]})
          for rows in (("b: P + N -> PN by E",), ("b: E + N -> EN", "c: EN + P -> E + PN"))))],
    # Every row making it of nothing, whatever their order.
    *[(("a: SKP2 + CKS1 -> SC", *rows), "SKP2() >> SC() @ k*amount(obj_from_1_0)", (),
       r"how much CKS1 there is follows from its rows \['.', '.'\]") for rows in permutations(
        ("b: E2F1 increases CKS1", "c: MYC increases CKS1"))],
    # Turned back on what it leaves open, a mark is taken for one that was never there.
    *[((f"s: {k} phosphorylates {x}{{{on}}} at S1", f"p: {h} dephosphorylates {x} at S1",
        f"e: {g}", f"g: {x}{{pS1, {on}}} -> B by CBL"),
       f"{x}(S1='u') >> B() @ k*amount(enz_0)/(1+amount(enz_1))*(1+amount({read}))"
       f"*amount(subj{of})", (), {"activated_by": [k, g.split()[0], "CBL"], "inhibited_by": [h]})
      for k, x, on, h, g, read, of in (
        ("SRC", "EGFR", "activity:on", "PTPN1", "EGF activates EGFR", "subj_2", "_3"),
        ("K", "Z", "gtpbound:on", "H", "G is a GEF for Z", "gef", ""))],
    # A mark on a form held is the row's to take, named whole.
    *[((f"a: K phosphorylates ERBB2{{{held}}} at Y877", f"b: ERBB2{{pY877{left}}} -> ERBX"),
       "ERBB2() >> ERBX() @ k", (),
       r"which row 'a' makes: write that row a step of it, `ERBB2\{" + form)
      for held, left, form in (("!EGFR", "", r"-pY877, !EGFR\}"), ("~EGFR", "", r"-pY877, ~EGFR\}"),
                               ("ubK9", "", r"ubK9, -pY877\}"))],
    # The step to write is found whatever comes first, and only where the rows can take it.
    *[(rows, "TES() >> None @ k", (), "write that row a step of it, `DHEA -> nothing`")
      for rows in permutations(("a: DHEA -> AND by HSD3B1", "b: AND -> TES by HSD17B3",
                                "d: UGT2B17 decreases TES", "c: CYP17A1 increases AND"))
      if rows[-1][0] in "dc"],
    (("c: PTPN1 dephosphorylates EGFR at Y1068", "d: EGFR -> EGFRX by CBL"),
     "EGFR(Y1068='u') >> EGFRX() @ k", (),
     r"takes `EGFR\{-pY1068\}`, which row 'c' makes: bind it apart$"),
    # Of several rows making what is folded, one of what they take.
    (("a: H dephosphorylates Z at S1", "c: K phosphorylates Z{@nucleus} at S1",
      "d: Z{@cytoplasm} -> Z{@nucleus} by M", "e: Z{@nucleus} -> Z{@cytoplasm} by CRM",
      "b: Z{pS1} -> B"), "Z(loc='nucleus', S1='u') >> B() @ k/(1+amount(enz_0))*(1+amount(enz_1))"
     "*(1+amount(subj_2))/(1+amount(subj_3))", (),
     r"write what one of those takes, `sub_0\(S1='p'\)` or `obj_from_2\(\)`"),
    # Another row's use of what a loss takes does not make it lead anywhere.
    (("a: S -> P by E", "c: P is methylated at R2", "e: L decreases P"),
     "S() >> P(R2='n') @ k*amount(subj_0)/(1+amount(subj_2))", (),
     r"rows \['c'\] only use one thing up"),
    # An input one row makes of another is read as one of the two.
    *[(("a: S + S -> D", "b: F decreases D", "c: M -> F"),
       f"S() + S() >> D() @ k/(1+amount(obj_from_0_2)){rate}", (), verdict) for rate, verdict in (
        ("", {"inhibited_by": ["M"]}), ("/(1+amount(subj))", r"how much M and F .*\['c'\]"))],
    # What uses up the ADP the scheme writes works against it, though it make the ATP again, and
    # rows undoing each other change nothing but what they turn; with these left out, going round,
    # it is a step.
    *[((_PFK, *rows), f"{scheme}{rate}", (),
       {"activated_by": ["PFKL", *up], "inhibited_by": down}) for scheme, rows, rate, up, down in (
        (_PFK_LAW, ("c: ADP -> ATP by CKM",), "/(1+amount(subj_1))", [], ["CKM"]),
        ("F6P() >> FBP() @ k*amount(subj_0)", ("c: ADP -> ATP by CKM", "t: LYN activates CKM"),
         "*amount(subj_1)*(1+amount(subj_2))", ["CKM", "LYN"], []),
        ("F6P() >> FBP() @ k*amount(subj_0)", (_CKB, "c: ADP -> ATP by CKM"),
         "/(1+amount(subj_1))*amount(subj_2)", ["CKM"], ["CKB"]))],
    *[((_PFK, *rows), f"{_PFK_LAW}{rate}", (),
       rf"more of what rows \[{', '.join(repr(r[0]) for r in rows)}\] do "
       r"changes neither how fast `F6P\(\) \+ ATP\(\) >> FBP\(\) \+ ADP\(\)` runs nor, in "
       r"a way that would, anything its rate reads: read what they do change \((CRE|GDP), ")
      for rows, rate in (
        ((_CKB, _CKM), "/(1+amount(subj_1))/(1+amount(subj_2))"),
        ((_CKB, _CKM, "s: SRC activates CKB", "t: LYN activates CKM"),
         "/(1+amount(subj_1))/(1+amount(subj_2))/(1+amount(subj_3))/(1+amount(subj_4))"),
        # Each in as many rows as its enzyme takes.
        ((_CKB, "c: CKM + PCR + ADP -> CX", "d: CX -> CKM + CRE + ATP",
          "e: CX -> CKM + PCR + ADP"), "/(1+amount(subj_1))/(1+amount(obj_from_0_2))"),
        (("b: CKB + CRE -> CB1", "c: CB1 + ATP -> CB2", "d: CB2 -> CKB + PCR + ADP",
          "e: CKM + PCR -> CM1", "f: CM1 + ADP -> CM2", "g: CM2 -> CKM + CRE + ATP"),
         "/(1+amount(obj_from_0_1))/(1+amount(obj_from_0_4))"),
        (("b: ATP + GDP -> ADP + GTP by NME1", "c: ADP + GTP -> ATP + GDP by NME1"),
         "/(1+amount(subj_1))"))],
    ((_PFK, _CKB, _CKM), f"{_PFK_LAW}/(1+amount(subj_1))/(1+amount(subj_2))"
     "*(1+amount(obj_from_0_1))", (), {}),
    ((_PFK, _CKB, _CKM, "s: SRC activates CKB", "t: LYN activates CKM"),
     f"{_PFK_LAW}/(1+amount(subj_1))/(1+amount(subj_2))/(1+amount(obj_from_0_1))"
     "/(1+amount(subj_3))/(1+amount(subj_4))", (),
     {"modulated_by": ["CKB", "CRE", "CKM", "SRC", "LYN"]}),
    (("a: PIP2 + ATP -> PIP3 + ADP by PIK3CA", "p: PIP3 -> PIP2 by PTEN", _CKB, _CKM),
     "PIP2() + ATP() >> PIP3() + ADP() @ k*amount(subj_0)/(1+amount(subj_1))/(1+amount(subj_2))"
     "/(1+amount(subj_3))", (), r"more of what rows \['b', 'c'\] do changes neither how fast"),
    # An enzyme making what uses up its product does both, however many rows it does so in.
    *[(("a: S -> P by E", *rows), f"S() >> P() @ k*(1+amount(subj_0)){rate}", (),
       {"modulated_by": ["E"], "inhibited_by": others}) for rows, rate, others in (
        (("b: X + P -> W by E",), "", []),
        (("b: X -> M by E", "c: M + P -> W by G"),
         "/(1+amount(obj_from_1))/(1+amount(subj_2))", ["X", "G"]),
        (("b: X + E -> EX", "d: EX -> M + E", "c: M + P -> W by G"),
         "/(1+amount(obj_from_0_1))/(1+amount(subj_3))", ["X", "G"]))],
    *[(("a: G6P -> F6P by GPI", "b: F6P + ATP -> FBP + ADP by PFKL", f"c: {of} by G6PD",
        "d: PGL -> F6P by TALDO1"),
       "G6P() + ATP() >> FBP() + ADP() @ k*amount(subj_0)*amount(subj_1)*(1+amount(subj_2))"
       "*(1+amount(subj_3))", (), {"activated_by": ["GPI", "PFKL", "TALDO1"],
                                   "modulated_by": ["G6PD"]})
      for of in ("G6P + NADP -> PGL + NADPH", "G6P -> PGL")],
    # Beside a way of one row as of two, whatever either gives off, but as an enzyme's one.
    *[((f"a: S{x} -> P{y} by J", "b: S -> M by K", "c: M -> P by L"),
       "S() >> P() @ k*(1+amount(subj_0))*(1+amount(subj_1))*(1+amount(subj_2))", (),
       {"activated_by": ["J", "L"], "modulated_by": ["K"]})
      for x, y in (("", ""), (" + ATP", " + ADP"))],
    (("a: S -> P by J", "b: K + S -> KS", "c: KS -> K + P"),
     "S() >> P() @ k*(1+amount(subj_0))*(1+amount(obj_from_0_1))", (),
     {"activated_by": ["J", "K"]}),
    # One product made at once and the other by a further row.
    (("a: S -> P + Q by J", "b: S -> P + R by K", "c: R -> Q by L"),
     "S() >> P() + Q() @ k*(1+amount(subj_0))*(1+amount(subj_1))*(1+amount(subj_2))", (),
     {"activated_by": ["J", "L"], "modulated_by": ["K"]}),
    # A reaction that makes nothing has no product to make more of.
    (("a: S -> I by K", "b: I is degraded", "c: S is degraded"),
     "S() >> None @ k*(1+amount(subj_0))", (), {"modulated_by": ["K"]}),
    *[(("a: PIP2 + ATP -> PIP3 + ADP by PIK3CA", "b: PIP3 activates AKT1",
        "c: AKT1 phosphorylates FOXO1 at S1", *more),
       f"FOXO1(S1='u') >> FOXO1(S1='p') @ k*amount(enz_2)*(1+amount(subj_0)){rate}", (),
       verdict) for more, rate, verdict in (
        ((), "", {"activated_by": ["PIK3CA", "AKT1"]}),
        (("d: ADP + FOXO1{-pS1} -> Z",), "/(1+amount(obj_from_0_3))", {
            "activated_by": ["PIK3CA", "AKT1"], "inhibited_by": ["ADP"]}))],
    (("a: PEP + ADP -> PYR + ATP by PKM", "b: PYR -> X by GPT", "c: X -> ALA by G2",
      "d: ALA -> PYR by GPT2", "i: ALA inhibits PKM"),
     "PEP() + ADP() >> PYR() + ATP() @ k*amount(subj_0)/(1+amount(obj_from_0_1))/(1+amount(subj_1))"
     "*(1+amount(subj_2))*(1+amount(subj_3))", (),
     {"activated_by": ["PKM", "GPT2"], "inhibited_by": ["PYR", "GPT"], "modulated_by": ["G2"]}),
    # Nor is what a row makes on a site the scheme leaves out needed by the next.
    (("b: B -> A by P", "c: B + A -> C", "a: B{-pS1} -> B{pS1} by J",
      "d: A phosphorylates B at S1"),
     "obj_from_0_2() >> obj_to_0_2() @ k*amount(subj_2)/(1+amount(subj_0))*(1+amount(enz))", (),
     {"activated_by": ["J"], "inhibited_by": ["P"], "modulated_by": ["A"]}),
    # Rows turning what the reaction takes into what else its rate reads, and back, tell nothing.
    *[((f"a: {row} by HK1", "b: GLC -> SORBITOL by AKR1B1", "c: SORBITOL -> GLC by SORD",
        "d: SORBITOL inhibits HK1"), f"{scheme} @ k*amount(subj_0)/(1+amount(subj_1))"
       "*(1+amount(subj_2))/(1+amount(subj_3))", (),
       r"given how much SORBITOL there is, which its rate reads, rows \['b', 'c'\] change nothing")
      for row, scheme in (("GLC -> G6P", "GLC() >> G6P()"),
                          ("GLC + ATP -> G6P + ADP", "GLC() + ATP() >> G6P() + ADP()"))],
    # In two rows as in one, whatever either gives off.
    (("a: ACID + ALC -> ESTER + H2O by DGAT1", "b: ESTER -> MX + ALC by LIPE",
      "c: MX -> ACID by LIPF"), "ACID() + ALC() >> ESTER() + H2O() @ k*amount(subj_0)"
     "/(1+amount(subj_1))*(1+amount(subj_2))", (),
     {"activated_by": ["DGAT1", "LIPF"], "inhibited_by": ["LIPE"]}),
    (("a: FBP -> DHAP + G3P by ALDOA", "b: DHAP -> GOLP by GPD1",
      "c: DHAP + NADPH -> LAL + NADP by GPD1L", "d: LAL -> GOLP by H"),
     "FBP() >> GOLP() + G3P() @ k*amount(subj_0)*amount(subj_1)*(1+amount(subj_2))"
     "*(1+amount(subj_3))", (), {"activated_by": ["ALDOA", "GPD1", "H"],
                                 "modulated_by": ["GPD1L"]}),
    # Another way is made of what goes into the product, not of what a drain takes beside.
    *[(("a: F6P -> FBP by PFKL", "b: FBP -> DHAP + G3P by ALDOA", "c: DHAP -> GOLP by GPD1",
        source, "e: INH + DHAP -> INHD"), "F6P() >> GOLP() + G3P() @ k*amount(subj_0)"
       "*amount(subj_1)*amount(subj_2)*(1+amount(subj_3))/(1+amount(obj_from_0_4))", (), verdict)
      for source, verdict in (
        ("d: IL6 increases FBP", {"activated_by": ["PFKL", "ALDOA", "GPD1", "IL6"],
                                  "inhibited_by": ["INH"]}),
        ("d: X -> FBP by IL6", r"by row 'd', its rows do another way, `X -> G3P \+ GOLP`"))],
    # What binds the product is read, whatever uses up a form of it nothing makes.
    ((*_MOVE, "c: S{@nucleus} binds MOB1", "e: S{acK9} -> SX by SRC"),
     "S(K9='y', loc='cytoplasm', mob1=None) >> S(K9='n', loc='nucleus', mob1=None) "
     "@ k*amount(enz)/(1+amount(subj))", (), "row 'c' .* is read nowhere"),
    ((*_MOVE, "c: S{@nucleus} binds MOB1", "e: S{acK9} -> SX by SRC"),
     "S(K9='y', loc='cytoplasm', mob1=None) >> S(K9='n', loc='nucleus', mob1=None) "
     "@ k*amount(enz)/(1+amount(subj))/(1+amount(members_1_2))", (),
     r"takes `S\{acK9, @cytoplasm, ~MOB1\}`, which nothing forms: seed it"),
    # An enzyme's complex that another row uses up, or that acts, is no one conversion's.
    (("a: S -> P by K", "b: E + X -> QX", "c: QX -> E + Y", "d: QX + P -> Z"),
     "S() >> P() @ k*amount(subj_0)/(1+amount(obj_from_0_1))/(1+amount(obj_from_1_1))", (),
     {"activated_by": ["K"], "inhibited_by": ["E", "X"]}),
    *[(("a: S -> P by K", "b: E + X -> QX", "c: QX -> E + Y", "d: QX activates K"),
       "S() >> P() @ k*amount(subj_0)*(1+amount(obj_from_0_1))*(1+amount(obj_from_1_1))" + more,
       (), verdict) for more, verdict in (
        ("", {"activated_by": ["K", "E", "X"]}),
        ("*(1+amount(subj_3))", r"given how much .*QX there is, .*rows \['b', 'c'\]"))],
    # More of an input is told by the flux of the reaction at steady state: what is lost with it (R)
    # or held by it a while (S, by X) is less of that, and a kinase of what makes itself is more.
    (("a: L binds R", "b: R{!L} is degraded", "c: R phosphorylates S at S1", "z: R is produced"),
     "S(S1='u') >> S(S1='p') @ k/(1+amount(members_0_0))", (), {"inhibited_by": ["L"]}),
    (("s: S -> P by K", "b: S + X -> SX", "u: SX -> S + X"),
     "S() >> P() @ k*amount(subj_0)/(1+amount(obj_from_1_1))", (),
     {"activated_by": ["K"], "inhibited_by": ["X"]}),
    (("a: A increases A", "d: P phosphorylates A at S1"),
     "None >> A(S1='p') @ k*(1+amount(enz_1))", (), {"activated_by": ["P"]}),
    # A row is judged as it is written: split over QX, HK1 keeps the ATP PK makes from HK2.
    *[(("p: PEP + ADP -> PYR + ATP by PK", *hk1, "k: GLC + ATP -> G6P + ADP by HK2"),
       f"PEP() + GLC() >> PYR() + G6P() @ k*(1+amount(subj_0))*(1+amount({read}))", (),
       {"activated_by": ["PK", *up], "modulated_by": both}) for hk1, read, up, both in (
        (("h: GLC + ATP -> G6P + ADP by HK1",), "subj_1", ["HK1"], []),
        (("h: HK1 + GLC + ATP -> QX", "i: QX -> HK1 + G6P + ADP"), "obj_from_0_1", [],
         ["HK1"]))],
]]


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


# ------------------------------------------------------------------------------- the corpus
@pytest.mark.parametrize("rows, law, reaction, implied, apart, seeds", _BUILDS)
def test_a_chain_builds_the_reaction_its_rows_add_up_to(rows, law, reaction, implied, apart, seeds):
    built, definitions = _folded(rows, law, apart=[(row, "indra_default") for row in apart])
    end = _end(_build(built, *definitions, seeds=_seeds(*seeds)))
    assert (reaction and said(end), _kinds(end)) == (reaction, implied)


@pytest.mark.parametrize("rows, law, apart, match", _REFUSED)
def test_a_chain_is_told_why_it_is_refused(rows, law, apart, match):
    built, definitions = _folded(rows, law, apart=apart)
    with pytest.raises(MechanismError, match=match):
        _build(built, *definitions)


def _under(rows, scheme, apart, seeds):
    """The emission of the joined ``rows`` under ``scheme``, beside ``apart``."""
    return _end(_build([(rows, "fold"), *((row, "indra_default") for row in apart)], _scheme(
        _row(rows[-1])["statement"]["type"], scheme, *(("k", "Ki") if "Ki" in scheme else ("k",)),
        policy="fold"), seeds=_seeds(*seeds)))


# ------------------------------------------------------------------------------- invariants
def _otherwise(rows, scheme) -> tuple[tuple, str]:
    """The same binding told another way: its rows last to first, each role of its scheme by its
    row's position, bare or not before, and a comment naming a state no row writes."""
    over = tuple(stmts_from_json([with_defaults(_row(r)["statement"]) for r in rows]))
    n, agents = len(over), schemes._agents(over)

    def role(m: re.Match) -> str:
        name = m[0]
        if name not in agents:
            return name
        if not any(name == f"{of}_{i}" for i, s in enumerate(over) for of in schemes.role_agents(s)):
            i, name = next((i, f"{of}_{i}") for i, s in enumerate(over)
                           for of, a in schemes.role_agents(s).items()
                           if of == name and name_key(a) == name_key(agents[name]))
        of, _, i = name.rpartition("_")
        return f"{of}_{n - 1 - int(i)}"

    told = re.sub(r"\b[a-z]\w*\b(?!=)", role, scheme)
    told = re.sub(r"\bmod_(\d+)", lambda m: f"mod_{n - 1 - int(m[1])}", told)
    return tuple(rows[::-1]), f"{told}  # act='inactive', S99='p'"


_CORPUS += [(*case[:3], (), case[3], False) for case in [
    # What is only turned round is one amount, in whatever order its forms are named, and counts
    # what each holds of it.
    (("a: R2 + ATP -> R + R by F", "b: R + R -> R2 + ATP by E", "c: S + ATP -> P by R"),
     "S() + ATP() >> P() @ k*amount(subj_0)*amount(subj_1)*amount(subj_2)", (),
     {"modulated_by": ["F", "R", "E"]}),
    (("s: GLC -> G6P by HK1", "b: HK1 + G6P -> HX", "u: HX -> HK1 + G6P"),
     "GLC() >> G6P() @ k*amount(subj)*amount(obj_from_2)", (), {"modulated_by": ["HK1", "HX"]}),
    (("k: SHC1 -> SHC1P by SRC", "d: MET + MET + SHC1 -> METD by HGF",
      "u: METD -> MET + MET + SHC1 by CBL", "a: MET + SHC1 -> METS", "b: METS -> MET + SHC1"),
     "SHC1() >> SHC1P() @ k*amount(subj_1)*amount(subj_2)", (),
     {"modulated_by": ["HGF", "CBL"]}),
    # A form goes back to what is left once all it took on is lost, whichever row makes it.
    (("a: MDM2 + TP53 -> MT", "b: MT + UB -> MTU", "c: MTU -> MDM2", "d: MT -> MDM2 + TP53",
      "e: TP53 -> TP53N by KPNA1"), "TP53() >> TP53N() @ k/(1+amount(obj_from_0_0))", (),
     {"inhibited_by": ["MDM2"]}),
    *[((*rows, "e: EAB -> E + W", "f: S -> P by EB"),
       "S() >> P() @ k*(1+amount(obj_from_1_1))/(1+amount(obj_from_1_0))", (),
       {"activated_by": ["B"], "inhibited_by": ["A"]}) for rows in permutations((
           "a: E + A -> EA", "b: E + B -> EB", "c: EA + B -> EAB", "d: EB + A -> EAB"))
      if rows[0][0] == "a" and rows[1][0] == "b"],
    (("a: CCNB1 binds CDK1", "f: FZR1 binds CCNB1", "d: CCNB1{!FZR1} is degraded",
      "z: CDK1{!CCNB1} phosphorylates RB1 at S807", "y: CCNB1 is produced"),
     "RB1(S807='u') >> RB1(S807='p') @ k*amount(members_1_0)/(1+amount(members_0_1))", (),
     {"activated_by": ["CDK1"], "inhibited_by": ["FZR1"]}),
    (("a: CCNA2 decreases AXIN1{!LATS1}", "b: AXIN1{~LATS1} binds IRS1", "c: LATS1 binds AXIN1",
      "d: S -> P by IRS1{~AXIN1}", "z: AXIN1 is produced"),
     "S() >> P() @ k*amount(subj_0)*amount(members_0_2)", (),
     {"activated_by": ["CCNA2", "LATS1"]}),
    # No complex is there that only a binding run backward would leave.
    (("l: L binds R", "d: R{!L} binds C", "t: K phosphorylates R{!C} at S1"),
     "R(S1='u') >> R(S1='p') @ k*amount(members_0_0)*amount(members_1_1)", (),
     {"activated_by": ["L", "C"]}),
    (("a: MDM2 decreases PTPN11{!PPP2CA}", "b: PTPN11{!PPP2CA} binds RELA",
      "c: RELA{!PTPN11} is degraded", "d: PPP2CA binds PTPN11", "e: S -> P by RELA{~PTPN11}",
      "z: PTPN11 is produced", "y: RELA is produced"),
     "S() >> P() @ k*amount(subj_0)/(1+amount(members_0_3))", (),
     {"activated_by": ["MDM2"], "inhibited_by": ["PPP2CA"]}),
    (("a: GSK3B binds AXIN1", "b: AXIN1{!GSK3B} binds CTNNB1", "c: CTNNB1{!AXIN1} is degraded",
      "d: TNKS decreases AXIN1{!GSK3B}", "e: CTNNB1{~AXIN1} increases MYC",
      "y: AXIN1 is produced", "z: CTNNB1 is produced"),
     "None >> MYC() @ k/(1+amount(members_0_0))", (),
     "row 'd' .*TNKS, an input of it, is read"),
    # Turning one form into another that the next row treats alike does not lead on by it.
    (("a: MAP2K1 phosphorylates MAPK1 at Y187", "b: MAP2K2 phosphorylates MAPK1{pY187} at T185",
      "c: DUSP6 dephosphorylates MAPK1 at T185", "d: MAPK1{pT185} phosphorylates ELK1 at S383"),
     "ELK1(S383='u') >> ELK1(S383='p') @ k*amount(enz_0)", (),
     "row 'c' .*DUSP6, an input of it, is read"),
    # Nor is a partner that no row asks for one of the drug's own.
    *[(("a: DRUG binds R", "k: K phosphorylates R at S1", "c: R{pS1} -> D by F"),
       f"R(S1='u') >> D() @ k*amount({by})", (), r"more of what rows \['a'\]")
      for by in ("enz", "members_0_0")],
    # An enzyme flows out of each form leaving all that is no enzyme, and none flows in.
    (("a: AXIN1 + CTNNB1 -> AC", "b: AC + GSK3B -> ACG", "c: ACG -> AXIN1 + GSK3B + PCTNNB1",
      "d: TCF7L2 increases AXIN1", "e: CREB1 increases GSK3B", "f: CTNNB1 -> PCTNNB1 by GSK3B",
      "z: AXIN1 is degraded", "y: GSK3B is degraded"),
     "CTNNB1() >> PCTNNB1() @ k*(1+amount(subj_3))*(1+amount(subj_4))", (),
     {"activated_by": ["CREB1"], "modulated_by": ["TCF7L2"]}),
    (("a: AXIN1 + GSK3B -> AG", "b: AG + CTNNB1 -> AGC", "c: AGC -> AXIN1 + GSK3B + PCTNNB1",
      "d: TCF7L2 increases AXIN1", "f: CTNNB1 -> PCTNNB1 by AXIN1", "z: AXIN1 is degraded"),
     "CTNNB1() >> PCTNNB1() @ k*(1+amount(subj_3))*(1+amount(obj_from_1_0))", (),
     {"activated_by": ["TCF7L2"], "modulated_by": ["GSK3B"]}),
    (("a: GLC -> G6P by HK1", "b: PGI + G6P -> PGX", "c: PGX -> PGI + F6P", "d: F6P -> FBP by PFKL",
      "e: G6P -> F6P by GPI2", "m: MYC increases PGI",
      "z: PGI is degraded"), "GLC() >> FBP() @ k*(1+amount(subj_5))", (),
     {"activated_by": ["MYC"]}),
    (("a: HK1 + GLC -> HKG", "b: HKG -> HKX", "c: HKX + PI -> HKP", "d: HKP -> HK1 + G6P",
      "f: GLC + PI -> G6P by GCK", "x: HIF1A increases HK1", "z: HK1 is degraded"),
     "GLC() + PI() >> G6P() @ k*(1+amount(subj_5))*(1+amount(subj_4))", (),
     {"activated_by": ["GCK", "HIF1A"]}),
    # What two rows turn is no enzyme where another makes it.
    *[(("a: FUM -> MAL by FH", "b: MAL -> OAA by MDH2", f"c: {back} by MDH1"),
       "FUM() >> OAA() @ k*amount(subj_1)/(1+amount(subj_2))", (),
       {"activated_by": ["MDH2"], "inhibited_by": ["MDH1"]})
      for back in ("OAA + NADH -> MAL", "OAA + NADH -> MAL + NAD")],
    # A partner the scheme leaves out is one, wherever in a complex it is.
    (("d: EGF binds EGFR", "e: EGFR{!EGF} binds EGFR{!EGF}",
      "p: EGFR{!EGFR} transphosphorylates at Y1068", "q: PTPN1 dephosphorylates EGFR at Y1068"),
     "EGFR(Y1068='u') >> EGFR(Y1068='p') @ k*amount(members_0_0)/(1+amount(enz_3))", (),
     {"activated_by": ["EGF"], "inhibited_by": ["PTPN1"]}),
    # What drains an intermediate is read itself, whatever else it takes; a drain that acts only
    # through a kinase stands for it.
    *[(("a: S -> I by E", "c: I -> P by G", f"d: {drain} by U"), "S() >> P() @ k*amount(subj_0)", (),
       "row 'd' .*U, an input of it, is read") for drain in ("I -> W", "I + G -> IG")],
    (("k: ATM phosphorylates TP53 at S15", "p: PPM1D dephosphorylates TP53 at S15",
      "m: MDM2 decreases TP53{-pS15}", "z: TP53{pS15} increases CDKN1A",
      "y: TP53{-pS15} is produced"),
     "None >> CDKN1A() @ k/(1+amount(enz_1))/(1+amount(subj_2))", (),
     {"inhibited_by": ["PPM1D", "MDM2"]}),
    # What goes round flows where two such would else keep each other from turning.
    (("a: ATP -> ADP by ATP1A1", "b: PCR + ADP -> CRE + ATP by CKM",
      "c: CRE + ATP -> PCR + ADP by CKB", "d: ADP activates PRKAA1",
      "s: PRKAA1 phosphorylates ACACA at S79"), "ACACA(S79='u') >> ACACA(S79='p') @ "
     "k*amount(subj_0)/(1+amount(subj_1))*(1+amount(subj_2))", (),
     {"activated_by": ["ATP1A1", "CKB"], "inhibited_by": ["CKM"]}),
    # A complex of two enzymes flows out with either, whichever row comes first.
    (("d: D decreases CDK2", "x: X increases CCNA2", "b: CCNA2 + CDK2 + S -> CS",
      "c: CS -> CCNA2 + CDK2 + P", "g: G increases CCNA2", "h: CDK2 decreases G",
      "z: CCNA2 is degraded", "y: CDK2 is produced", "w: G is produced"),
     "S() >> P() @ k*amount(subj_1)/(1+amount(subj_0))", (),
     {"modulated_by": ["D"], "activated_by": ["X"]}),
    (("b: CCNA2 + CDK2 + S -> CS", "c: CS -> CCNA2 + CDK2 + P", "g: G increases CCNA2",
      "h: CDK2 decreases G", "y: G is produced", "z: CCNA2 is degraded"),
     "S() >> P() @ k*amount(subj_3)", (), {"modulated_by": ["CDK2"]}),
    # How much there is of what the rows make and remove follows from them: what does so is read.
    *[(("a: S -> P by E", "g: G increases E", f"h: K {verb} G", f"y: G is {back}",
        "z: E is degraded"), f"S() >> P() @ k{rate}", (), said)
      for verb, back, rate, said in (
        ("decreases", "produced", "*(1+amount(subj_1))", r"reads G, .* rows \['y'\], .* \['h'\]"),
        ("increases", "degraded", "*(1+amount(subj_1))*(1+amount(subj_2))",
         r"reads G, .* rows \['h'\], .* \['y'\]"),
        ("decreases", "produced", "/(1+amount(subj_2))", {"inhibited_by": ["K"]}),
        ("increases", "degraded", "*(1+amount(subj_2))", {"activated_by": ["K"]}))],
    # How much there is of a complex follows from the rows making and removing what it holds.
    *[(("a: S -> P by CDK2", "b: CDK2 + CDKN1A -> CX", "u: CX -> CDKN1A + CDK2 by SKP2",
        "d: STUB1 decreases CDK2", "z: CDK2 is produced"), "S() >> P() @ k*amount(subj_2)"
       f"/(1+amount(subj_3))/(1+amount({of}))", (), verdict) for of, verdict in (
        ("obj_from_1_1", {"activated_by": ["SKP2"], "inhibited_by": ["CDKN1A", "STUB1"]}),
        ("obj_from_2", r"reads CX, and how much CDK2 there is follows from its rows \['z'\]"))],
    # What stands for a row does with more read too.
    (("a: A phosphorylates X1 at S1", "d: A decreases X1{pS1}", "b: B phosphorylates X2 at S1",
      "e: B decreases X2{pS1}",
      "k: C{-pS1} + X1{pS1} + X2{pS1} -> C{pS1} + X1{pS1} + X2{pS1}",
      "s: C{pS1} phosphorylates T at Y1",
      "z: X1{-pS1} is produced", "y: X2{-pS1} is produced"), "T(Y1='u') >> T(Y1='p') @ "
     "k*amount(enz_0)*amount(enz_2)*(1+amount(obj_from_0_4))", (),
     {"modulated_by": ["A", "B"], "activated_by": ["C"]}),
    # Rows that only undo each other are named at once, whatever else is read.
    (("a: ATP -> ADP by ATP1A1", "m: ADP -> ATP by ATP5F1A", "b: PCR + ADP -> CRE + ATP by CKM",
      "c: CRE + ATP -> PCR + ADP by CKB", "d: ADP activates PRKAA1",
      "s: PRKAA1 phosphorylates ACACA at S79"), "ACACA(S79='u') >> ACACA(S79='p') @ "
     "k*amount(subj_0)/(1+amount(subj_1))", (), r"more of what rows \['b', 'c'\] do"),
    # An enzyme that goes round stays, whatever else it turns on the way.
    (("a: KYAT1 + KYN -> C", "b: C -> KYAT1 + KYNA", "d: KYAT1 + GLN -> KYAT1N + OGM",
      "e: KYAT1N + PYR -> KYAT1 + ALA", "f: KYN -> HK by KMO"), "KYN() >> KYNA() @ "
     "k*amount(obj_from_0_0)*amount(obj_from_1_3)/(1+amount(obj_from_1_2))/(1+amount(subj))", (),
     {"activated_by": ["KYAT1", "PYR"], "inhibited_by": ["GLN", "KMO"]}),
    (("a: A + S -> AS", "b: AS + E -> AES", "c: AES -> A + E + P", "d: E + S -> EX + Q",
      "e: EX + J -> E + P"), "S() >> P() @ k*(1+amount(obj_from_0_0))*(1+amount(obj_from_1_4))",
     (), {"modulated_by": ["A"], "activated_by": ["J"]}),
    # Destroyed in its complex too, it gives back what that holds.
    (("a: E{~S} + S{~E} -> E{!S}", "b: E{!S} -> E{~S} + P", "c: BTRC decreases E",
      "f: S{~E} -> P by F", "z: E is produced"),
     "S(e=None) >> P() @ k/(1+amount(subj_2))*(1+amount(subj_3))", (),
     {"activated_by": ["F"], "inhibited_by": ["BTRC"]}),
    (("a: E + S -> ES", "b: ES -> E + P", "d: ES -> S by BTRC", "f: S -> P by F"),
     "S() >> P() @ k*(1+amount(obj_from_0_0))/(1+amount(subj_2))*(1+amount(subj_3))", (),
     {"activated_by": ["E", "F"], "inhibited_by": ["BTRC"]}),
    # In whatever order a complex is put together.
    *[(("a: AXIN1 + CTNNB1 -> AC", "b: AC + GSK3B -> ACG", "c: ACG -> AXIN1 + GSK3B + PCTNNB1",
        f"d: {by} AXIN1", "f: CTNNB1 -> PCTNNB1 by CK1", f"z: AXIN1 is {back}"),
       "CTNNB1() >> PCTNNB1() @ "
       f"k*(1+amount(obj_from_1_1))*(1+amount(subj_4)){rate}", (), verdict)
      for by, back, rate, verdict in (
        ("TCF7L2 increases", "degraded", "*(1+amount(subj_3))",
         {"activated_by": ["GSK3B", "TCF7L2", "CK1"]}),
        ("TNKS decreases", "produced", "/(1+amount(subj_3))",
         {"activated_by": ["GSK3B", "CK1"], "inhibited_by": ["TNKS"]}))],
    # What a row makes of another's product does not flow in by itself.
    (("a: GLC + ATP -> G6P + ADP by HK1", "b: ATP + UDP -> ADP + UTP by NME1",
      "c: ATP + GDP -> ADP + GTP by NME2", "d: GTP + UDP -> GDP + UTP by NME3",
      "e: UTP + GDP -> UDP + GTP by NME4", "f: ADP -> ATP by ATP5F1A", "g: SLC28A1 increases UTP",
      "z: UTP is degraded"),
     "GLC() >> G6P() @ k*amount(subj_0)*(1+amount(subj_3))*(1+amount(subj_4))*(1+amount(subj_6))"
     "*(1+amount(subj_5))/(1+amount(subj_1))/(1+amount(subj_2))", (),
     {"activated_by": ["HK1", "ATP5F1A"], "inhibited_by": ["NME1", "NME2"],
      "modulated_by": ["NME3", "NME4", "SLC28A1"]}),
    # Nor does what a row makes of what the reaction takes, whatever it hands back later.
    (("a: GLC + ATP -> G6P + ADP by HK1", "b: G6P + ADP -> PYR + ATP by PKM",
      "c: G6P + ATP -> FBP + ADP by PFKL"),
     "GLC() >> PYR() @ k*(1+amount(obj_from_1_0))/(1+amount(subj_2))", (),
     {"modulated_by": ["ATP"], "inhibited_by": ["PFKL"]}),
    (("a: GAP + NAD + ADP -> PYR + NADH + ATP by GAPDH", "b: PYR + NADH -> LAC + NAD by LDHA",
      "c: MAL + NAD -> OAA + NADH by MDH1"),
     "GAP() + ADP() >> LAC() + ATP() @ k*amount(subj_0)*(1+amount(subj_2))", (),
     {"activated_by": ["GAPDH"], "modulated_by": ["MDH1"]}),
    # A cofactor that goes round is no enzyme, and stays when the enzyme's complex is lost.
    (("a: PFKL + F6P + ATP -> PFKX", "b: PFKX -> PFKL + FBP + ADP",
      "c: FBP + ADP -> PYR + ATP by PKM", "d: PCR + ADP -> CRE + ATP by CKM"), "F6P() >> PYR() @ "
     "k*amount(obj_from_0_0)*amount(subj_2)*(1+amount(subj_3))", (),
     {"activated_by": ["PFKL", "PKM"], "modulated_by": ["CKM"]}),
    # A complex lost gives back all it holds, in whatever order it was put together.
    (("a: APBB1 binds APP", "b: BACE1 binds APP", "c: APP{!BACE1} -> CTF + BACE1",
      "d: MYC increases BACE1", "z: BACE1 is degraded"),
     "APP(bace1=None) >> CTF() @ k*amount(subj)", (),
     r"more of what rows \['a'\] do changes neither"),
    # An enzyme removed in its complex too is one, in states as in names.
    (("a: MAP2K1 binds MAPK1{-pT185}",
      "b: MAPK1{-pT185, !MAP2K1} -> MAPK1{pT185, ~MAP2K1} + MAP2K1",
      "c: MAP2K2 phosphorylates MAPK1{~MAP2K1} at T185", "d: STUB1 decreases MAP2K1",
      "z: MAP2K1 is produced"),
     "MAPK1(T185='u',map2k1=None) >> MAPK1(T185='p',map2k1=None) @ "
     "k*amount(enz_2)/(1+amount(subj_3))", (),
     {"activated_by": ["MAP2K2"], "inhibited_by": ["STUB1"]}),
    # A way back at a cost is one in states too.
    (("a: PPP2CA dephosphorylates RB1 at S807", "b: RB1{-pS807} + ATP -> RB1{pS807} by CDK4"),
     "RB1(S807='p') >> RB1(S807='u') @ k*amount(enz)/(1+amount(subj))", (),
     "is taken back by row 'b', .* which changes more than it does"),
    # One enzyme may make both things the next row takes of each other.
    (("a: ACCOA -> MALCOA by ACACA", "f: ACCOA + MALCOA -> FA by FASN", "l: FA activates PPARG"),
     "PPARG(activity='inactive') >> PPARG(activity='active') @ k*amount(subj_0)", (),
     {"modulated_by": ["ACACA"]}),
    # A row binding what its own driver makes is stood for by that, as is one in a feedback loop.
    (("s: MDM2{~TP53} decreases MDM4", "a: TP53 binds MDM2", "b: TP53 increases MDM2",
      "z: MDM2 is degraded"),
     "MDM4() >> None @ k*amount(subj_2)", (), {"activated_by": ["TP53"]}),
    (("t: TP53{~MDM2} increases MDM2", "b: MDM2 binds TP53", "x: TP53{~MDM2} increases CDKN1A",
      "z: MDM2 is degraded"),
     "None >> CDKN1A() @ k*amount(members_1_1)", (), {"activated_by": ["TP53"]}),
    *[(("p: IKBKB decreases NFKBIA", "b: NFKBIA binds RELA", *loop,
        "s: RELA{~NFKBIA} increases IL6"), "None >> IL6() @ k*amount(subj_0)", (),
       {"activated_by": ["IKBKB"]}) for loop in (
        ("z: NFKBIA is produced",), ("n: RELA{~NFKBIA} increases NFKBIA",))],
    # So is what makes it marked, and it comes in only as its row writes it.
    *[(("s: S -> P by E{pS1}", "h: H phosphorylates E at S1", f"g: {row}", *more), "S() >> P() @ "
       f"k*amount(enz){rate}", (), verdict) for row, more, rate, verdict in (
        ("G increases E{-pS1}", ("z: E is degraded",), "*amount(sub)",
         r"reads E, .* rows \['g'\], .* \['z'\]"),
        ("G increases E{pS1}", ("y: E{-pS1} is produced", "z: E is degraded"),
         "*(1+amount(subj_2))", {"activated_by": ["H", "G"]}),
        ("G increases E{pS1}", ("z: E is degraded",), "*(1+amount(subj_2))",
         r"no path leads from \['h'\]"),
        ("G decreases E", ("z: E{-pS1} is produced",), "/(1+amount(subj_2))",
         {"activated_by": ["H"], "inhibited_by": ["G"]}))],
    # Where only an amount further up would do, the one it would replace is named.
    (("s: E{pS1} increases P", "a: X dephosphorylates E at S1", "b: Y -> X"),
     "None >> P() @ k/(1+amount(enz))", (),
     r"given how much X there is, .*rows \['b'\] .*: read what acts on that, .*in place of it, or"),
    # Lost to nothing or to something else, what goes round is lost.
    *[(("a: GAP + NAD -> BPG + NADH by GAPDH", "b: NADH + PYR -> NAD + LAC by LDHA", f"c: NAD {to}",
        "e: PYR -> ALA by GPT", *more), "PYR() >> ALA() @ k*amount(subj_3)/(1+amount(subj_0))"
       "/(1+amount(subj_1))", (), {"activated_by": ["GPT"], "inhibited_by": ["GAPDH", "LDHA"]})
      for to, *more in (("is degraded", "z: NAD is produced"), ("-> NAM",))],
    *[(("a: STUB1 decreases PKM", "b: HSPA8 + PKM -> HP", "c: HP -> HSPA8 + PKM",
        "d: PEP -> PYR by PKM", "z: PKM is produced"),
       f"PEP() >> PYR() @ k/(1+amount(subj_0))/(1+amount({of}))", (), verdict) for of, verdict in (
        ("obj_from_0_1", {"inhibited_by": ["STUB1", "HSPA8"]}),
        ("obj_to_1", r"reads HP, and how much PKM there is follows from its rows \['z'\]"))],
    # Nor, in a state no row gives it, one a row binds in another.
    (("d: GRB2 binds EGFR{pY1068}", "c: EGFR{pY1068, !GRB2} phosphorylates GAB1 at Y627",
      "a: CBL decreases EGFR{-pY1068}", "y: EGFR{pY1068} is produced", "z: EGFR is degraded"),
     "GAB1(Y627='u') >> GAB1(Y627='p') @ k*amount(members_0_0)*amount(subj)", (),
     r"no path leads from \['a'\]"),
    (("d: N binds SB{pS1}", "c: SB{pS1, !N} phosphorylates T at Y9",
      "b: K phosphorylates SB at S1", "a: K2 decreases SB{-pS1}", "z: SB{-pS1} is produced"),
     "T(Y9='u') >> T(Y9='p') @ k*amount(members_0_0)*amount(enz_2)/(1+amount(subj))", (),
     {"activated_by": ["N", "K"], "inhibited_by": ["K2"]}),
    # Nor is what is made and lost read bound, what binds it is.
    *[(("a: L binds R", "b: R{!L} is degraded", "c: R phosphorylates S at S1", "y: R is produced",
        "d: PP dephosphorylates S at S1"), f"S(S1='u') >> S(S1='p') @ k/(1+amount({read}))"
       "/(1+amount(enz_4))", ("z: L binds R", "v: R is produced"), verdict) for read, verdict in (
        ("obj_1", r"reads R\{!L\}, and how much R there is follows from its rows \['y'\]"),
        ("members_0_0", {"inhibited_by": ["L", "PP"]}))],
    # A product works by every row it is in, here against K, and what inhibits K only where that is
    # not read.
    (("a: S -> P by K{activity:on}", "b: P inhibits K", "c: P + M -> PM", "d: M inhibits K"),
     "S() >> P() @ k/(1+amount(subj_1))/(1+amount(subj_3))", (), {"inhibited_by": ["P", "M"]}),
    # A molecule there bound from the start needs no row to bind it, one a row turns does.
    *[(("k: RAF1 phosphorylates MEK{!KSR1} at S218", "p: PPP2CA dephosphorylates MEK at S218",
        "m: MEK{pS218} phosphorylates ERK at T185"),
       "ERK(T185='u') >> ERK(T185='p') @ k*amount(enz_0)/(1+amount(enz_1))", (),
       {"activated_by": ["RAF1"], "inhibited_by": ["PPP2CA"]})],
    (("k: SRC phosphorylates EGFR{!EGF} at Y1068", "p: PTPN1 dephosphorylates EGFR at Y1068"),
     "sub_0(mod_0='off') >> sub_0(mod_0='on') @ k*amount(enz_0)/(1+amount(enz_1))",
     ("x: EGF binds EGFR",), {"activated_by": ["SRC"], "inhibited_by": ["PTPN1"]}),
    # An amount counts what the reaction takes and makes bound as it does marked, but of an enzyme
    # turning its own kind; that a pair of what the reaction takes forms needs no reading.
    (("b: EGF binds EGFR", "k: K phosphorylates EGFR{!EGF} at Y1068"),
     "members_0_0(egfr=None) + members_1_0(egf=None, Y1068='u') "
     ">> members_0_0(egfr=1) % members_1_0(egf=1, Y1068='p') @ k/(1+amount(members_1_0))", (),
     r"reads EGFR, which counts both the EGFR\{-pY1068, ~EGF\} .* and the EGFR\{pY1068, !EGF\}"),
    *[(("d: EGFR binds EGFR", f"t: EGFR{{!EGFR}} {turned} at Y1068"),
       f"EGFR(Y1068='u') >> EGFR(Y1068='p') @ {law}", (), {})
      for turned in ("phosphorylates EGFR{!EGFR}", "autophosphorylates")
      for law in ("k", "k*amount(members_0_0)")],
    (("d: A binds A", "k: K phosphorylates A{!A} at S1"), "A(S1='u') >> A(S1='p') @ k*amount(enz)",
     (), {"activated_by": ["K"]}),
    # A form made of a free one, taking nothing on, holds nothing either.
    (("a: FOXO3 -> FP by AKT1", "b: FP -> FOXO3 by PPP2CA", "c: FP + YWHAZ -> FPY",
      "f: FPY -> FY by PPP1CA", "d: FY -> FOXO3 by SIAH1", "e: SUC -> FUM by FP"),
     "SUC() >> FUM() @ k*amount(subj_3)*amount(subj_4)/(1+amount(subj_1))"
     "/(1+amount(obj_from_1_2))", (),
     {"inhibited_by": ["PPP2CA", "YWHAZ"], "modulated_by": ["PPP1CA", "SIAH1"]}),
    # What an enzyme another row makes holds flows out, but where it works by that.
    (("a: EGFR -> EGFRP by SRC", "c: EGFR + CBL -> EC", "d: EGFRP + CBL -> EPC",
      "e: EC -> EGFR by CTSB", "f: GAB1 -> GAB1P by EPC"),
     "GAB1() >> GAB1P() @ k*amount(subj_0)*amount(obj_from_1_1)*(1+amount(subj_3))", (),
     {"activated_by": ["SRC", "CTSB"], "modulated_by": ["CBL"]}),
    (("a: EGFR -> EGFRP by SRC", "b: EGFRP -> EGFR by PTPN1", "c: EGFR + CBL -> EC",
      "d: EGFRP + CBL -> EPC", "e: EC -> EGFR by CTSB", "f: GAB1 -> GAB1P by EPC"),
     "GAB1() >> GAB1P() @ k*amount(obj_from_1_2)*(1+amount(subj_4))/(1+amount(subj_1))", (),
     {"activated_by": ["CTSB"], "inhibited_by": ["PTPN1"], "modulated_by": ["CBL"]}),
    (("a: MDM2 binds TP53", "b: UBE2D1 decreases TP53{!MDM2}", "e: E2F1 increases MDM2",
      "c: TP53{~MDM2} increases CDKN1A", "z: MDM2 is degraded", "y: TP53 is produced"),
     "None >> CDKN1A() @ k/(1+amount(subj_1))/(1+amount(subj_2))", (),
     {"inhibited_by": ["UBE2D1", "E2F1"]}),
    # Rows with nothing in common with the reaction but its product, that make it, are another
    # reaction's, in one row a turn or two; not once they act on it, only copy it or use it up.
    *[((*rows, "a: S -> P by E"), f"S() >> P() @ k*(1+amount({read}))", (),
       r"has nothing in common with row 'b' .*but what it makes, made there by another") for
      rows, read in (
        (("b: P -> X by F", "c: X -> P by G"), "subj_1"),
        (("b: P + M -> PM", "c: PM -> P + M"), "obj_from_1_0"),
        (("b: F + X -> C1", "c: C1 -> F + P", "d: F + P -> C2", "e: C2 -> F + X"),
         "obj_from_0_0"), (("b: J increases P",), "subj_0"),
        (("b: J increases Y", "c: Y -> P by G"), "subj_0"))],
    (("a: S -> P by E", "b: P -> X by F", "c: X -> P by G", "d: X inhibits E"),
     "S() >> P() @ k*(1+amount(subj_2))/(1+amount(subj_1))/(1+amount(subj_3))", (),
     {"activated_by": ["G"], "inhibited_by": ["F"], "modulated_by": ["X"]}),
    (("a: S -> P by E", "b: J + P -> PJ", "c: PJ -> J + P + P"),
     "S() >> P() @ k*(1+amount(obj_from_0_1))", (), {"activated_by": ["J"]}),
    # What is offered to read is none the next check refuses.
    (("m: MTOR phosphorylates RPS6KB1 at T389", "f: RPS6KB1 phosphorylates RICTOR at T1135",
      "g: RICTOR{pT1135} inhibits MTOR"),
     "sub_0(mod_0='off') >> sub_0(mod_0='on') @ k*amount(enz_0)", (),
     r"write it as RPS6KB1\{-pT389\} or RPS6KB1\{pT389\} and read it by its role"),
    (("r: RAF1 phosphorylates MEK at S218", "m: MEK{pS218} phosphorylates ERK at T185",
      "i: ERK{pT185} inhibits RAF1"), "ERK(T185='u') >> ERK(T185='p') @ k*amount(enz_0)", (),
     r"read it by its role \(`subj`\), or bind"),
    # A loop beside it that comes to nothing is not the nearest reaction.
    (("a: S + ATP -> P + ADP by J", "m: CRE + ATP -> PCR + ADP by CKM",
      "n: PCR + ADP -> CRE + ATP by CKB"), "S() >> P() @ k*amount(subj_0)", (),
     r"the nearest they come is `S \+ ATP -> P \+ ADP`"),
]]


_CASCADE = ("a: RAF1 phosphorylates MAP2K1 at S218", "b: PPP2CA dephosphorylates MAP2K1 at S218",
            "c: MAP2K1{pS218} phosphorylates MAPK1 at T185",
            "d: MAPK1{pT185} phosphorylates ELK1 at S383")
_DECOY = ("a: S -> P by E", "b: F + E -> FE", "c: H + F -> HF", "d: L decreases F",
          "z: F is produced")
_CETUX = ("a: EGF binds EGFR", "b: EGFR{!EGF} phosphorylates SHC1 at Y317", "c: CETUX binds EGFR")
_GLYC = ("a: F6P + ATP -> FBP + ADP by PFKL", "b: FBP + ADP -> PYR + ATP by PKM")
_TWICE = ("a: ERK -> ERKP by MEK1", "b: ERKP -> ERKPP by MEK2", "c: ERKPP -> ERK by DUSP6",
          "e: ELK1 -> ELK1P by ERKPP")
_ACSL = ("k: FA -> KET by HMGCS2", "a: FA + COA + ATP -> FACOA + AMP by ACSL1",
         "t: FACOA -> FA + COA by ACOT7")
_CORPUS += [(*case[:3], (), case[3], False) for case in [
    # A kinase and its phosphatase are each read, however far from the reaction.
    *[(_CASCADE, f"ELK1(S383='u') >> ELK1(S383='p') @ k{rate}", (), verdict) for rate, verdict in (
        ("*amount(enz_0)", "row 'b' .*PPP2CA, an input of it, is read nowhere"),
        ("/(1+amount(enz_1))", "row 'a' .*RAF1, an input of it, is read nowhere"),
        ("*amount(enz_0)/(1+amount(enz_1))",
         {"activated_by": ["RAF1"], "inhibited_by": ["PPP2CA"]}))],
    *[(("s: ELK1 -> ELK1P by ERKP", "a: MEK + ERK -> ME", "b: ME -> MEK + ERKP",
        "c: DUSP6 + ERKP -> DE", "d: DE -> DUSP6 + ERK"),
       f"ELK1() >> ELK1P() @ k*amount(subj){rate}", (), verdict) for rate, verdict in (
        ("", "row 'a' .*MEK, an input of it, is read nowhere"),
        ("*amount(obj_from_0_1)", "row 'c' .*DUSP6, an input of it, is read nowhere"),
        ("*amount(obj_from_0_1)/(1+amount(obj_from_0_3))",
         {"activated_by": ["ERKP", "MEK"], "inhibited_by": ["DUSP6"]}))],
    # So is each row taking away an enzyme by something of its own.
    (("a: CDK2 + RB1 -> CR", "b: CR -> CDK2 + RB1P", "c: STUB1 decreases CDK2",
      "d: CDK2 + CDKN1A -> CI", "z: CDK2 is produced"),
     "RB1() >> RB1P() @ k/(1+amount(subj_2))", (),
     "row 'd' .*CDKN1A, an input of it, is read nowhere"),
    (_DECOY, "S() >> P() @ k*amount(subj_3)", (), "row 'c' .*H, an input of it, is read nowhere"),
    # What makes that thing stands for it, never the step's enzyme.
    (("a: CDK2{~CDKN1A} phosphorylates RB1 at S807", "b: CDKN1A binds CDK2",
      "x: TP53 increases CDKN1A", "z: CDKN1A is degraded"),
     "RB1(S807='u') >> RB1(S807='p') @ k/(1+amount(subj))", (), {"inhibited_by": ["TP53"]}),
    # What the reaction takes stands for no row acting by what is made of it.
    (("a: HMGCOA -> MEV by HMGCR", "c: MEV inhibits HMGCR"),
     "HMGCOA() >> MEV() @ k*amount(obj_from)*amount(subj_0)", (),
     "row 'c' .*MEV, an input of it, is read nowhere"),
    # It does for one acting by what the steps make on the way, which no rate may read.
    *[(("a: G -> H by E", "b: H inhibits E", "z: H -> L by F"), f"G() >> L() @ k{rate}", (),
       verdict) for rate, verdict in (
        ("*amount(obj_from_0)", {}), ("*amount(subj_2)", {"activated_by": ["F"]}),
        ("*amount(subj_0)", "row 'b' .*G is read nowhere: .*, or F by its"))],
    # More of it changes no way back of its own.
    (("a: S -> P by E", "b: S -> Q by F", "c: Q -> S by G", "d: Q -> R by H"),
     "S() >> P() @ k*amount(subj_2)/(1+amount(subj_1))/(1+amount(subj_3))", (),
     {"activated_by": ["G"], "inhibited_by": ["F", "H"]}),
    # What turns a form of the product stands for what acts by that, written or not.
    *[(("a: S -> P by E", f"b: {turn}", f"c: {form} inhibits E"), f"S() >> {made} @ k{rate}", (),
       {"inhibited_by": [of]}) for turn, form, of, rate in (
        ("P binds N", "P{!N}", "N", "/(1+amount(members_1_1))"),
        ("K phosphorylates P at S1", "P{pS1}", "K", "/(1+amount(enz_1))")) for made in (
        "P()", "P(n=None)" if of == "N" else "P(S1='u')")],
    # One that nothing read could make count is named before one that is not read.
    *[(_CETUX, f"SHC1(Y317='u') >> SHC1(Y317='p') @ k{rate}", (),
       r"more of what rows \['c'\] do changes neither") for rate in (
        "*amount(members_0_0)", "*amount(members_0_0)/(1+amount(members_0_2))")],
    # Rows undoing each other change what they turn, whatever else the reaction makes.
    *[(_ACSL, f"FA() >> KET() @ k/(1+amount(subj_1))/(1+amount({of})){rate}", (), verdict)
      for of, name in (("obj_from_1_1", "COA"), ("obj_from_2", "FACOA")) for rate, verdict in (
        ("", "row 't' .*ACOT7, an input of it, is read nowhere"),
        ("*(1+amount(subj_2))", {"modulated_by": ["ACSL1", name, "ACOT7"]}))],
    ((_PFK.replace(" + ADP", ""), _CKB, _CKM), "F6P() + ATP() >> FBP() @ k*amount(subj_0)"
     "*(1+amount(obj_from_0_2))/(1+amount(subj_1))*(1+amount(subj_2))", (),
     {"activated_by": ["PFKL"], "modulated_by": ["CKB", "PCR", "CKM"]}),
    # A copy starts as what is made anew does.
    (("x: TEFF -> TEFF + TEFF by IL2", "i: PDL1 inhibits TEFF", "a: TUMOR -> DEAD by TEFF",
      "z: TEFF is degraded"),
     "TUMOR() >> DEAD() @ k*amount(subj_0)/(1+amount(subj_1))", (),
     {"activated_by": ["IL2"], "inhibited_by": ["PDL1"]}),
    # A product has the sign of what more of it does where it acts, by one row or more.
    *[(("a: S -> P by E", *rows), f"S() >> P() @ k{rate}", (), verdict)
      for rows, rate, verdict in (
        (("b: P inhibits F", "e: F decreases P"),
         "*amount(subj_0)*(1+amount(subj_1))/(1+amount(subj_2))",
         {"activated_by": ["E", "P"], "inhibited_by": ["F"]}),
        (("b: P activates G", "c: G inhibits F", "e: F decreases P"),
         "*amount(subj_0)*(1+amount(subj_1))*(1+amount(subj_2))/(1+amount(subj_3))",
         {"activated_by": ["E", "P", "G"], "inhibited_by": ["F"]}),
        (("b: P inhibits F", "c: P activates F", "d: F decreases P"),
         "*amount(subj_0)/(1+amount(subj_1))/(1+amount(subj_3))",
         {"activated_by": ["E"], "inhibited_by": ["F"], "modulated_by": ["P"]}),
        (("b: P + E -> PE", "c: P increases F", "d: F decreases E", "y: F is degraded",
          "z: E is produced"),
         "/(1+amount(subj_2))", {"inhibited_by": ["P"]}))],
    (("a: H2O2 inhibits GPD1", "b: PIP2 -> DAG + H2O2 + DAG", "c: H2O2 -> W1 by GPD1",
      "d: W1 activates GPD1"), "PIP2() >> DAG() + DAG() + H2O2() @ k*(1+amount(subj_0))"
     "/(1+amount(subj_2))/(1+amount(subj_3))", (),
     {"activated_by": ["H2O2"], "inhibited_by": ["GPD1", "W1"]}),
    # What makes or removes an enzyme of the steps has its sign, in however many rows it turns.
    *[(("a: HK1 + GLC -> HKG", "b: HKG -> HK1 + G6P", "c: GLC -> G6P by HK2", *rows),
       f"GLC() >> G6P() @ k*(1+amount(subj_2)){rate}", (), verdict)
      for *rows, rate, verdict in (
        ("x: MYC increases HK1", "z: HK1 is degraded", "*(1+amount(subj_3))",
         {"activated_by": ["HK2", "MYC"]}),
        ("x: MDM2 decreases HK1", "z: HK1 is produced", "/(1+amount(subj_3))",
         {"activated_by": ["HK2"], "inhibited_by": ["MDM2"]}))],
    # An enzyme used up with what its row takes, nothing of it given back.
    (("a: S -> P by E", "d: E + I -> EI by E", "x: X increases I"),
     "S() >> P() @ k/(1+amount(subj_2))", (), {"inhibited_by": ["X"]}),
    # What is made in exchange for a cofactor is no form of it, whatever else turns that.
    *[((*_GLYC, *rows), "F6P() >> PYR() @ k*amount(subj_0)*amount(subj_1)/(1+amount(subj_2))", (),
       {"activated_by": ["PFKL", "PKM"], kind: [name]}) for *rows, kind, name in (
        ("c: ENTPD1 decreases ATP", "z: ATP is produced", "inhibited_by", "ENTPD1"),
        ("c: PCR + ADP -> CRE + ATP by CKM", "modulated_by", "CKM"))],
    (("a: GAP + NAD -> PYR + NADH by GAPDH", "c: PYR + NADH -> LAC + NAD by LDHA",
      "d: OAA + NADH -> MAL + NAD by MDH1"),
     "GAP() >> LAC() @ k*amount(subj_0)*amount(subj_1)/(1+amount(subj_2))", (),
     {"activated_by": ["GAPDH", "LDHA"], "modulated_by": ["MDH1"]}),
    (("a: PYR + NADH -> LAC + NAD by LDHA", "b: MAL + NAD -> OAA + NADH by MDH1",
      "c: OAA -> MAL by MDH2", "d: FUM -> MAL by FH1"),
     "PYR() + NADH() >> LAC() + NAD() @ k/(1+amount(subj_1))/(1+amount(subj_2))"
     "/(1+amount(subj_3))", (), {"inhibited_by": ["MDH1", "MDH2", "FH1"]}),
    # An enzyme's complexes flow out where it does, giving back what it works on.
    *[((*rows, "h: X increases F", "i: F decreases E", "x: X increases E", "z: F is degraded"),
       f"S() >> P() @ k*(1+amount(subj_{i + 2}))", (), {"activated_by": ["X"]}) for i, rows in (
        (1, ("a: S -> P by E",)), (2, ("a: E + S -> ES", "b: ES -> E + P")))],
    (("a: HK1 + GLC -> HKG", "b: HKG -> HK1 + G6P by F", "c: MYC increases HK1",
      "d: INH inhibits F", "z: HK1 is degraded"),
     "GLC() >> G6P() @ k*amount(subj_1)*(1+amount(subj_2))/(1+amount(subj_3))", (),
     {"activated_by": ["F", "MYC"], "inhibited_by": ["INH"]}),
    (("a: CLP + PRE -> CP", "d: CP -> CLP + PLUS + MINUS", "b: MINUS -> MINUS + PLUS by POLA",
      "c: MINUS -> MINUS + MINUS by POLB", "x: X increases CLP", "z: CLP is degraded"),
     "PRE() >> PLUS() + MINUS() @ k*amount(subj_4)*(1+amount(subj_2))*(1+amount(subj_3))", (),
     {"activated_by": ["POLA", "POLB", "X"]}),
    (("a: S -> I by E", "b: I -> P by G{activity:on}", "g: A activates G", "c: E + T -> ET",
      "d: ET -> E + A", "e: T -> A by F", "x: X increases E", "z: E is degraded"),
     "S() >> P() @ k*(1+amount(subj_5))*(1+amount(subj_6))", (), {"activated_by": ["F", "X"]}),
    # A row changing what is read alone, and with that held nothing, drives nothing.
    (("p: PARP1 -> CPARP by CASP3{~XIAP}", "x: XIAP binds CASP3",
      "b: XIAP{~CASP3} binds DEC{~XIAP}", "m: XIAP -> XC by HTRA2", "e: DEC inhibits HTRA2",
      "z: XIAP is produced"),
     "PARP1() >> CPARP() @ k*amount(subj_0)*(1+amount(subj_3))/(1+amount(members_1_2))", (),
     r"more of what rows \['b'\] do changes neither"),
    # Rows undoing each other are each read, in however many forms they turn a molecule.
    *[(rows, f"{scheme} @ k{rate}", (), verdict) for rows, scheme, *each in (
        (_TWICE, "ELK1() >> ELK1P()",
         ("/(1+amount(subj_2))", "row 'a' .*MEK1, an input of it, is read nowhere"),
         ("*amount(subj_1)", "row 'a' .*MEK1, an input of it, is read nowhere"),
         ("*amount(subj_0)", "row 'c' .*DUSP6, an input of it, is read nowhere"),
         ("*amount(subj_0)/(1+amount(subj_2))",
          {"activated_by": ["MEK1"], "inhibited_by": ["DUSP6"]})),
        (("p: TCELL -> TCELL + TCELL by IL2", "q: TCELL -> TEX by PDCD1",
          "k: TUMOR -> DEBRIS by TCELL"), "TUMOR() >> DEBRIS()",
         ("/(1+amount(subj_1))", "row 'p' .*IL2, an input of it, is read nowhere"),
         ("*amount(subj_0)", "row 'q' .*PDCD1, an input of it, is read nowhere")),
        (("m: MYC increases TF", "u: UBE decreases TF", "t: TF increases GP", "k: M -> N by GP",
          "z: GP is degraded"), "M() >> N()",
         ("*amount(subj_0)", "row 'u' .*UBE, an input of it, is read nowhere")),
        (("s: BID -> TBID by CASP8", "b: BID + BCL2 -> BB", "c: BB -> BID + BCL2"),
         "BID() >> TBID()",
         ("*amount(obj_from_0)", "row 'b' .*BCL2, an input of it, is read nowhere")),
        (("b: PTPN1 dephosphorylates EGFR at Y1068", "c: GRB2 binds EGFR{pY1068}",
          "d: EGFR{pY1068, !GRB2} activates HRAS"),
         "HRAS(activity='inactive') >> HRAS(activity='active')",
         ("/(1+amount(enz))", "row 'c' .*GRB2, an input of it, is read nowhere")),
        (("b: EGFRP -> EGFR by PTPN1", "g: EGFRG -> EGFR + GRB2 by PTPN1",
          "c: GRB2 + EGFRP -> EGFRG", "d: HRAS0 -> HRASA by EGFRG"), "HRAS0() >> HRASA()",
         ("/(1+amount(subj_0))", "row 'c' .*GRB2, an input of it, is read nowhere")))
      for rate, verdict in each],
    (("z: YWHAB binds ATM", "f: PDPK1 phosphorylates ATM{~YWHAB} at Y551",
      "x: ATM{!YWHAB} -> ATM{~YWHAB} + YWHAB{~ATM} by CSNK2A1"),
     "ATM(Y551='u') >> ATM(Y551='p') @ k*amount(enz)*amount(subj)", (),
     "row 'z' .*YWHAB, an input of it, is read nowhere"),
    # A product tying up its own enzyme is recorded, whatever becomes of it there.
    *[(("a: E + S -> ES", "b: ES -> E + P", "c: P + E -> PE", f"d: PE -> E{out}"),
       "S() >> P() @ k*amount(obj_from_0_0)/(1+amount(obj_from_0_2))", (),
       {"modulated_by": ["E"], "inhibited_by": ["P"]}) for out in ("", " + W", " + P")],
    # A source stands for the kinase of what it makes, not for its phosphatase, cofactors or not.
    *[((load, turn, "c: GAGTP -> GAGDP by RGS4", "d: ATP -> CAMP by GAGTP"),
       f"ATP() >> CAMP() @ k*(1+amount({role}))/(1+amount(subj_2))", (), verdict)
      for load, turn, role, verdict in (
          ("a: GA -> GAGDP", "b: GAGDP -> GAGTP by ADRB2", "obj_from_0",
           {"activated_by": ["GA"], "inhibited_by": ["RGS4"]}),
          ("a: GDP + GA -> GAGDP", "b: GAGDP + GTP -> GAGTP + GDP by ADRB2", "obj_from_1_0",
           {"activated_by": ["GA"], "modulated_by": ["RGS4"]}))],
    # What is offered to read is there but by the rows.
    (("b: TP53{!MDM2} is degraded", "a: MDM2 binds TP53", "c: TP53{~MDM2} increases CDKN1A",
      "z: TP53 is produced"), "None >> CDKN1A() @ k", (),
     "effect: MDM2, an input of it, is read nowhere: read it by its "
     r"role \(`members_0_1`\), or bind"),
    # What most of the rows go by is named first.
    (("a: MEK -> MEKP by RAFA", "c: RASG activates RAFA", "d: RASD -> RASG by SOS1"),
     "MEK() >> MEKP() @ k", (), r"effect: SOS1 is read nowhere: .*, or bind"),
]]

_ERK = ("r: RAF phosphorylates MEK at S218", "p: PP dephosphorylates MEK at S218",
        "m: MEK{pS218} phosphorylates ERK at T185")
_MAPK1 = ("a: MAP2K1 phosphorylates MAPK1 at Y187", "b: DUSP6 dephosphorylates MAPK1{} at Y187",
          "c: MAPK1{pT185, pY187} inhibits MAP2K1")
_PEBP1 = ("p: PEBP1 binds RAF1", "a: AKT1 inhibits RAF1",
          "u: RAF1{!PEBP1} -> RAF1{~PEBP1} + PEBP1{~RAF1}", "q: PPP2CA activates RAF1")
_CORPUS += [(*case[:3], (), case[3], False) for case in [
    # What the rate reads is given: a row acting through that alone drives nothing, a partner it
    # does not give back being used up with it.
    *[(("a: S -> P by E", "g: G increases E", "k: K + G -> KG", f"l: KG -> {back}",
        "z: E is degraded"),
       "S() >> P() @ k*(1+amount(subj_1))/(1+amount(obj_from_0_2))", (), verdict)
      for back, verdict in (
        ("K", r"given how much K and G there is, .*rows \['k', 'l'\] change nothing else"),
        ("K + G", {"activated_by": ["G"], "inhibited_by": ["K"]}))],
    *[(("s: S -> P by E", *rows), "S() >> P() @ k*amount(subj_0)/(1+amount(obj_from_1_1))", (),
       verdict) for rows, verdict in (
        (("d: E + M -> X",), r"how much M and E there is, .*rows \['d'\] change nothing else"),
        (("d: E + M -> X", "u: X -> E + M"), {"activated_by": ["E"], "inhibited_by": ["M"]}))],
    # An amount read in any state tells nothing of how much of it is in the one that acts.
    *[(_ERK, f"ERK(T185='u') >> ERK(T185='p') @ k*amount(enz_0)*amount({read})/(1+amount(enz_1))",
       (), verdict) for read, verdict in (
        ("enz_2", r"how much MEK\{pS218\} there is, .*rows \['r', 'p'\] change nothing else"),
        ("sub_0", {"activated_by": ["RAF", "MEK"], "inhibited_by": ["PP"]}))],
    *[(("s: SORAFENIB binds RAF", "r: RAF{~SORAFENIB} phosphorylates MEK at S218"),
       f"MEK(S218='u') >> MEK(S218='p') @ k*amount({read})/(1+amount(members_0_0))", (), verdict)
      for read, verdict in (
        ("enz", r"rows \['s'\] .* read RAF \(`members_1_0`\) in place of RAF\{~SORAFENIB\}"),
        ("members_1_0", {"activated_by": ["RAF"], "inhibited_by": ["SORAFENIB"]}))],
    # A partner that binds what the others turn alike, bound or not, leaves what is free of it as it
    # is, whichever of these have a row back: it counts by how much is free, or by what it keeps.
    *[((*rows, "r: RAF1{~PEBP1} phosphorylates MAP2K1 at S218"),
       f"MAP2K1(S218='u') >> MAP2K1(S218='p') @ k*amount({read})/(1+amount(members_0_0)){by}", (),
       verdict if isinstance(verdict, str) else verdict | {
           "activated_by": ["RAF1", "PPP2CA"][:by.count("amount")]})
      for rows, by in ((_PEBP1[:2], "/(1+amount(subj))"), (_PEBP1[:3], "/(1+amount(subj))"),
                       (_PEBP1[:2] + _PEBP1[3:], "/(1+amount(subj_1))*(1+amount(subj_2))"),
                       (_PEBP1, "/(1+amount(subj_1))*(1+amount(subj_3))"))
      for read, verdict in (
        ("enz", r"rows \['p'(, 'u')?\] .* read RAF1 \(`\w+`\) in place of RAF1\{~PEBP1\}"),
        ("members_1_0", {"inhibited_by": ["PEBP1", "AKT1"]}))],
    ((_PEBP1[0], "a: AKT1 inhibits RAF1{~PEBP1}",
      "r: RAF1{~PEBP1} phosphorylates MAP2K1 at S218"),
     "MAP2K1(S218='u') >> MAP2K1(S218='p') @ k*amount(enz)/(1+amount(subj))"
     "*(1+amount(members_0_0))", (),
     {"activated_by": ["PEBP1", "RAF1"], "inhibited_by": ["AKT1"]}),
    *[(("m: PRKCA phosphorylates SRC at S12", "k: CSK inhibits SRC",
        "r: SRC{-pS12} phosphorylates CTTN at Y421"),
       f"CTTN(Y421='u') >> CTTN(Y421='p') @ k*amount({read})/(1+amount(subj))/(1+amount(enz_0))",
       (), verdict) for read, verdict in (
        ("enz_2", r"rows \['m'\] .* read SRC \(`\w+`\) in place of SRC\{-pS12\}"),
        ("sub_0", {"activated_by": ["SRC"], "inhibited_by": ["PRKCA", "CSK"]}))],
    *[(("z: ARRB1 binds SRC", "y: GRB7 binds SRC", "k: CSK inhibits SRC",
        "r: SRC{~ARRB1, ~GRB7} phosphorylates CTTN at Y421"),
       f"CTTN(Y421='u') >> CTTN(Y421='p') @ k*amount({read})/(1+amount(subj))"
       "/(1+amount(members_0_0))/(1+amount(members_0_1))", (), verdict) for read, verdict in (
        ("enz", r"rows \['z', 'y'\] .* read SRC \(`\w+`\) in place of SRC"),
        ("members_1_0", {"activated_by": ["SRC"], "inhibited_by": ["ARRB1", "GRB7", "CSK"]}))],
    # All there is of a molecule is signed with a part of it, read too, free to change with it.
    (("a: EGF binds EGFR", "b: EGFR{!EGF} phosphorylates SHC1 at Y317",
      "c: PRKCA inhibits EGFR{~EGF}"),
     "SHC1(Y317='u') >> SHC1(Y317='p') @ k*amount(members_1_0)/(1+amount(obj))"
     "*(1+amount(members_0_0))/(1+amount(subj_2))", (),
     {"activated_by": ["EGF"], "modulated_by": ["EGFR", "EGFR"], "inhibited_by": ["PRKCA"]}),
    (("a: YWHAB binds RAF1", "b: PEBP1 binds RAF1",
      "c: RAF1{~PEBP1} phosphorylates MAP2K1 at S218", "d: AKT1 inhibits RAF1{~YWHAB}"),
     "MAP2K1(S218='u') >> MAP2K1(S218='p') @ k*amount(members_1_0)*(1+amount(members_0_0))"
     "/(1+amount(subj_3))/(1+amount(members_0_1))/(1+amount(obj_3))", (),
     {"activated_by": ["YWHAB"], "modulated_by": ["RAF1", "RAF1"],
      "inhibited_by": ["PEBP1", "AKT1"]}),
    # What the reaction takes is not given, read too: what competes for it, or uses it up, inhibits.
    *[(("s: S -> P by E", *rows), f"S() >> P() @ k*amount(subj_0){by}/(1+amount({x}))", (),
       {"activated_by": ["E"], "inhibited_by": [y]}) for rows, x, y, s in (
        (("b: S + X -> SX", "u: SX -> S + X"), "obj_from_1_1", "X", "obj_from_0_0"),
        (("d: F decreases S",), "subj_1", "F", "obj_from"))
      for by in ("", f"/(1+amount({s}))")],
    # A step passing on only what is read does no more, whatever it makes beside that.
    *[((f"a: {row} by HK1", "b: G6P -> F6P by GPI"),
       f"{scheme} @ k*amount(subj_0)*(1+amount(obj_from_1))", (),
       r"given how much G6P there is, .*rows \['a'\] change nothing else") for row, scheme in (
        ("GLC -> G6P", "GLC() >> F6P()"),
        ("GLC + ATP -> G6P + ADP", "GLC() + ATP() >> F6P() + ADP()"))],
    # A state no row turns, which none of them tells apart, keeps its share, and is one that DUSP6
    # changes the other of where it asks for it.
    *[((_MAPK1[0], _MAPK1[1].replace("{}", of), _MAPK1[2]),
       "MAPK1(Y187='u') >> MAPK1(Y187='p') @ k*amount(enz_0)/(1+amount(enz_1))", (),
       {"activated_by": ["MAP2K1"], kind: ["DUSP6"]}) for of, kind in (
        ("", "inhibited_by"), ("{pT185}", "modulated_by"))],
]]



_RAF1 = ("b: RAF1 phosphorylates MAP2K1 at S218", "a: AKT1 inhibits RAF1",
         "c: STUB1 decreases RAF1")
_TO_MAP2K1 = "MAP2K1(S218='u') >> MAP2K1(S218='p') @ k"
_E2F1 = ("a: E2F1 increases MDM2", "b: CDKN2A binds MDM2",
         "c: MDM2{~CDKN2A} ubiquitinates TP53 at K370")
_CORPUS += [(*case[:3], (), case[3], False) for case in [
    # What a row removes another makes, and the other way about; its rows say how much there is.
    (_RAF1, f"{_TO_MAP2K1}/(1+amount(subj_1))/(1+amount(subj_2))", (),
     r"rows \['c'\] remove RAF1, and none makes it: .*`RAF1\{\.\.\.\} is produced`"),
    *[((*_RAF1, *more), f"{_TO_MAP2K1}/(1+amount(subj_1))/(1+amount(subj_2)){rate}", (), verdict)
      for *more, rate, verdict in (
        ("p: RAF1{activity:on} is produced", "", {"inhibited_by": ["AKT1", "STUB1"]}),
        ("p: RAF1{activity:on} is produced", "*amount(enz)",
         r"reads RAF1, and how much RAF1 there is follows from its rows \['p'\], .* \['c'\]"),
        ("p: RAF1{activity:off} is produced", "", r"no path leads from \['a'\]"),
        ("p: RAF1{activity:off} is produced", "q: PAK1 activates RAF1", "*amount(subj_4)",
         {"activated_by": ["PAK1"], "inhibited_by": ["AKT1", "STUB1"]}))],
    *[((*_E2F1, *more), "sub(mod_2='off') >> sub(mod_2='on') @ k*amount(subj_0)", (), verdict)
      for more, verdict in (
        ((), r"rows \['a'\] make MDM2, and none removes it: .*`MDM2 is degraded`"),
        (("d: MDM2 is degraded",), {"activated_by": ["E2F1"]}))],
    # What the reaction takes or makes needs none, nor a cofactor of one form.
    (("s: S -> P by E", "d: F decreases S"), "S() >> P() @ k*amount(subj_0)/(1+amount(subj_1))", (),
     {"activated_by": ["E"], "inhibited_by": ["F"]}),
    (("s: S -> P by E", "x: M + E -> X"), "S() >> P() @ k/(1+amount(obj_from_0_1))", (),
     {"inhibited_by": ["M"]}),
    # A row making one new, of nothing or of another, writes each state the others do.
    *[((*rows, row), f"{scheme} @ k{rate}", (), r"row 'p' makes .*, leaving unwritten "
       rf"{n} state\(s\) .*`{re.escape(said)}`") for rows, row, scheme, rate, n, said in (
        (_RAF1, "p: RAF1 is produced", _TO_MAP2K1[:-4], "/(1+amount(subj_1))/(1+amount(subj_2))", 1,
         "RAF1{activity:on}"),
        *((("s: S -> P by E{pS1, pS2}", "h: H phosphorylates E at S1",
            "j: J phosphorylates E at S2", "g: G decreases E"), row, "S() >> P()",
           "*amount(enz_1)*amount(enz_2)/(1+amount(subj_3))", n, "E{-pS1, -pS2}") for row, n in (
            ("p: E is produced", 2), ("p: E{-pS1} is produced", 1), ("p: PRO -> E", 2))),
        (("e: MRNA{@nucleus} moves from nucleus to cytoplasm", "d: MRNA is degraded",
          "l: MRNA{@cytoplasm} increases PROT"), "p: TF increases MRNA", "None >> PROT()",
         "*amount(subj_3)", 1, "MRNA{@nucleus}"))],
    # So does one between two steps, and how much there is of it is theirs to say.
    *[((a, "k: K phosphorylates B at S1", "c: B{pS1} -> C"), f"A() >> C() @ k*amount(enz){rate}",
       (), verdict) for a, rate, verdict in (
        ("a: A -> B", "", r"row 'a' makes B, leaving unwritten 1 state\(s\) .*`B\{-pS1\}`"),
        ("a: A -> B{-pS1}", "", {"activated_by": ["K"]}),
        ("a: A -> B{-pS1}", "*amount(sub)",
         r"reads B, and how much B there is follows from its rows \['a'\], .* \['c'\]"))],
    # What gives it back holds it, what it only meets does not.
    (("a: B -> A{pS1}", "b: A{pS1} phosphorylates S at S2", "c: A{pS1} + A{-pS1} -> D",
      "u: D -> A{pS1} + A{-pS1}"),
     "S(S2='u') >> S(S2='p') @ k*amount(obj_from_0)/(1+amount(obj_from_1_2))", (),
     {"activated_by": ["B"], "inhibited_by": ["A"]}),
    (("p: PARP1 -> CPARP by CASP3{~XIAP}", "x: XIAP binds CASP3", "b: XIAP{~CASP3} binds DEC",
      "m: XIAP -> XC by HTRA2", "e: DEC inhibits HTRA2"),
     "PARP1() >> CPARP() @ k*amount(subj_0)*(1+amount(subj_3))", (),
     r"rows \['m'\] remove XIAP, and none makes it"),
    # One no enzyme makes is the constant's, each row it leads to is not.
    *[(("a: CYCS binds APAF1", "b: APAF1 binds CASP9", "c: CASP9{!APAF1{!CYCS}} -> WASTE by XIAP",
        "d: CASP9 -> CASP9X by CASP8", "y: CYCS is produced", "z: APAF1 is produced"),
       f"CASP9() >> CASP9X() @ k*amount(subj_3){rate}", (), verdict) for rate, verdict in (
        ("", r"row 'c' .*: XIAP, an input of it, is read nowhere"),
        ("/(1+amount(subj_2))", {"activated_by": ["CASP8"], "inhibited_by": ["XIAP"]}))],
    # A way back of a step beside it, whatever drains what it gives back.
    (("a: SOS1 is a GEF for KRAS", "b: KRAS{gtpbound:on} -> KRAS{gtpbound:off}",
      "d: KRAS{gtpbound:on} phosphorylates RAF1 at S338", "c: LZTR1 decreases KRAS{gtpbound:off}",
      "p: KRAS{gtpbound:off} is produced"),
     "RAF1(S338='u') >> RAF1(S338='p') @ k*amount(gef)/(1+amount(subj_3))", (),
     {"activated_by": ["SOS1"], "inhibited_by": ["LZTR1"]}),
    # A row is judged by its own effect, whatever else its partner does in another.
    (("b: CDKN1A binds CDK2", "k: CDK2{~CDKN1A} phosphorylates RB1 at S807",
      "p: CDKN1A inhibits PCNA", "q: PCNA dephosphorylates RB1 at S807"),
     "RB1(S807='u') >> RB1(S807='p') @ k*amount(enz_1)*amount(subj)/(1+amount(members_0_0))", (),
     r"rows \['b'\] change nothing else .*read CDK2 "),
    # An amount counts what gives it back, and no more: not what is read beside it...
    (("i: RB1 + E2F1 -> RBE2F", "r: RBE2F -> RB1 + E2F1", "t: E2F1 increases CCNE1"),
     "None >> CCNE1() @ k*amount(subj)*amount(obj_to_0)/(1+amount(obj_to_0))", (),
     r"rows \['i', 'r'\] change nothing else"),
    (("s: RB1 -> RB1P by CC", "t: RB1 -> RB1P by CDK2", "k: CDKN1B + CC -> CCI",
      "l: CCI -> CDKN1B + CC", "g: CDK2 + CCNE1 -> CC"),
     "RB1() >> RB1P() @ k*(1+amount(subj_0))/(1+amount(obj_from_1_4))/(1+amount(obj_from_0_2))", (),
     {"activated_by": ["CC"], "inhibited_by": ["CDKN1B", "CCNE1"]}),
    # ...nor what gives back another state of it alone.
    (("s: S -> P by E{pS1}", "k: E{-pS1} -> E{pS1} by K", "h: PP dephosphorylates E at S1",
      "i: I + E{pS1} -> EI", "j: EI -> I + E{pS1}"),
     "S() >> P() @ k*amount(subj_1)*amount(obj_from_1)/(1+amount(enz))/(1+amount(obj_from_0_3))",
     (), r"given how much E\{-pS1\} and I there is, .*rows \['i', 'j'\] change nothing else"),
    # Amounts read that share their forms are each given.
    (("j: J phosphorylates M at T2", "s: S -> P by M{pT2}", "t: S -> P by M{pS1}",
      "v: S -> P by M{-pS1}"),
     "S() >> P() @ k*amount(enz)*(amount(subj_1)+amount(subj_2)+amount(subj_3))",
     ("w: W phosphorylates M at S1",), r"rows \['j'\] change nothing else"),
    (("k: K phosphorylates S at S1", "b: S{pS1} binds S", "p: S{!S} phosphorylates T at T1",
      "q: S{pS1, !S} dephosphorylates T at T1"),
     "T(T1='u') >> T(T1='p') @ k*amount(enz_0)*amount(enz_2)/(1+amount(enz_3))",
     ("v: S binds S", "w: W phosphorylates S at S1"), r"rows \['k', 'b'\] change nothing else"),
    # A row only turning what the scheme takes, primed by another or in two rows, does nothing more.
    (("j: CSNK1A1 phosphorylates CTNNB1 at S45", "k: GSK3B phosphorylates CTNNB1{pS45} at T41",
      "s: CTNNB1{-pT41} -> X by E"),
     "CTNNB1(T41='u') >> X() @ k*amount(subj)/(1+amount(enz_0)*amount(enz_1))", (), "'k'"),
    (("a: K + S{-pS1} -> KS", "b: KS -> K + S{pS1}", "s: S{-pS1} -> P by E"),
     "S(S1='u') >> P() @ k*amount(subj)/(1+amount(obj_from_0_0))", (), r"rows \['a', 'b'\]"),
]]


_TP53 = ("b: MDM2 binds TP53", "t: TP53{~MDM2} increases CDKN1A", "s: TP53 is produced")
_KRAS = ("g: SOS1 is a GEF for KRAS", "i: NF1 inhibits KRAS", "d: LZTR1 decreases KRAS",
         "r: KRAS{gtpbound:on} phosphorylates MAP2K1 at S218")
_MYC = {"a": "RASA1 binds MYC", "b": "MYC phosphorylates GRB2 at S7",
        "c": "STUB1 inhibits MYC{~DGKA}", "d": "ITPKA inhibits MYC{~RASA1}", "e": "DGKA binds MYC"}
_ES = ("m: S -> P by E2", "c: E + S -> ES", "d: ES -> E + S", "e: ES -> E + P", "k: K + E -> EK",
       "a: X increases E", "f: E is degraded")
_KSR1 = ("m: MAPK1{-pT185, ~MAP2K1} -> MAPK1{pT185, ~MAP2K1} by MAP2K2",
         "c: MAP2K1{~KSR1} binds MAPK1{-pT185}",
         "d: MAPK1{-pT185, !MAP2K1} -> MAPK1{-pT185, ~MAP2K1} + MAP2K1",
         "e: MAPK1{-pT185, !MAP2K1} -> MAPK1{pT185, ~MAP2K1} + MAP2K1",
         "k: KSR1 binds MAP2K1{~MAPK1}", "a: STUB1 decreases MAP2K1", "f: MAP2K1 is produced")
_SHC1 = ("b: SHC1{pS7} inhibits PPP2CA", "c: STUB1 binds PPP2CA",
         "d: PPP2CA{!STUB1} phosphorylates SHC1 at S7")
_TO_SHC1 = "SHC1(S7='u') >> SHC1(S7='p') @ k"
_YWHAZ = ("a: RAF1{pS338, ~YWHAZ} phosphorylates MAP2K1 at S218",
          "b: RAF1{!YWHAZ} -> RAF1{~YWHAZ} + YWHAZ by PRKCA", "c: PAK1 phosphorylates RAF1 at S338",
          "d: RAF1{pS338, !YWHAZ} phosphorylates MAP2K1 at S218",
          "e: PPP5C dephosphorylates RAF1 at S338", "f: YWHAZ binds RAF1")
_NICD = ("d: PPP2CA dephosphorylates NICD at S2514", "f: S -> P by NICD{-pS2514}")
_CORPUS += [(*case[:3], (), case[3], False) for case in [
    # A state turned into another by, or giving off, something more is neither made nor lost.
    (("h: HIF1A{-hydroxyP564} + O2 -> HIF1A{hydroxyP564} by EGLN1",
      "t: HIF1A{-hydroxyP564} increases VEGFA"), "None >> obj_1() @ k/(1+amount(subj_0))", (),
     {"inhibited_by": ["EGLN1"]}),
    (("a: MEK{pS218} -> MEK{-pS218} + PI by PP2A", "b: MEK{pS218} phosphorylates MAPK1 at Y187"),
     "sub_1(Y187='u') >> sub_1(Y187='p') @ k/(1+amount(subj_0))", (), {"inhibited_by": ["PP2A"]}),
    # What is made and lost is none of what stands for the partner it takes up.
    (_TP53 + ("d: TP53 is degraded",), "None >> obj_1() @ k", (),
     r"row 'b' .*: MDM2, an input of it, is read nowhere"),
    # A row that never runs, on a form none makes, removes nothing.
    (("t: HIF1A increases VEGFA", "s: HIF1A{-hydroxyP564} is produced",
      "d: VHL decreases HIF1A{hydroxyP564}"), "None >> obj_0() @ k/(1+amount(subj_2))", (),
     r"no path leads from \['d'\]"),
    # A source writes one activity, as it is told to, and what goes by another does nothing.
    *[((*_KRAS, f"s: {of} is produced"),
       f"{_TO_MAP2K1}*amount(gef_0)/(1+amount(subj_1))/(1+amount(subj_2))", (), verdict)
      for of, verdict in (("KRAS", r"`KRAS\{gtpbound:off\}`"),
                          ("KRAS{gtpbound:off}", r"more of what rows \['i'\] do changes neither"))],
    # A conversion is a source of what it makes, which comes in so alone.
    *[((c, z, *_NICD), "S() >> P() @ k*(1+amount(subj_0))/(1+amount(subj_1))*(1+amount(enz))", (),
       r"no path leads from \[.*'d'\]")
      for c in ("c: NOTCH1 -> NICD{-pS2514} by PSEN1", "c: PSEN1 increases NICD{-pS2514}")
      for z in ("z: FBXW7 decreases NICD", "z: FBXW7 decreases NICD{pS2514}")],
    # A complex counts as read what its rows make and lose, named or written.
    *[((*rows, "r: EGFR phosphorylates SHC1 at Y317", "s: EGFR is produced", "d: EGFR is degraded",
        f"v: {of} dephosphorylates SHC1 at Y317"),
       f"SHC1(Y317='u') >> SHC1(Y317='p') @ k/(1+amount(enz_{3 + len(rows)}))", (),
       r"reads .*, and how much EGFR there is follows from its rows \['s'\], .* \['d'\]")
      for rows, of in ((("b: CETUX + EGFR -> CE", "u: CE -> CETUX + EGFR"), "CE"),
                       (("b: CETUX binds EGFR",), "EGFR{!CETUX}"))],
    # Each amount read is given, one that shares all its forms with others too: a row is refused...
    (("a: T3 binds THRA", "b: THRA{!T3} activates POLR2A", "c: THRA{~T3} inhibits POLR2A",
      "d: NTP -> MYH6 by POLR2A"),
     "NTP() >> MYH6() @ k*(1+amount(members_0_0))/(1+amount(members_1_0))/(1+amount(subj_2))", (),
     r"given how much .*THRA.* there is, .*rows \['a'\] change nothing else"),
    # ...and an input signed only where it is so whichever of them is let go, in any order.
    *[(tuple(f"{x}: {_MYC[x]}" for x in order),
       "GRB2(S7='u') >> GRB2(S7='p') @ k" + "".join(
           f"{role}_{order.index(x)}))" for role, x in (
               ("*(1+amount(obj", "d"), ("*(1+amount(members_0", "e"), ("/(1+amount(subj", "c"),
               ("*(1+amount(obj", "c"), ("*(1+amount(members_0", "a"), ("/(1+amount(subj", "d"))),
       (),
       {"modulated_by": [x for x in order_ if x in ("RASA1", "DGKA")]})
      for order, order_ in (("abcde", ("RASA1", "DGKA")), ("edcba", ("DGKA", "RASA1")),
                            ("debac", ("RASA1", "DGKA")))],
    # Two states of one thing going round, by name, are each given, whatever else the rows make.
    *[(("e: ELK1 -> ELK1P by ERKP", *rows),
       "ELK1() >> ELK1P() @ k*amount(subj_0)*amount(subj_1)/(1+amount(subj_2))"
       "/(1+amount(obj_from_0_1))", (),
       r"given how much ERK.? and ERK.? there is, .*rows \['b', 'c'\] change nothing else")
      for rows in (("b: ERK -> ERKP by MEK", "c: ERKP -> ERK by DUSP6"),
                   ("b: ERK + ATP -> ERKP + ADP by MEK", "c: ERKP -> ERK + PI by DUSP6"))],
    (("a: S + NAD -> I + NADH by GAPDH", "b: I + NADH -> P + NAD by LDH",
      "c: CX + NADH -> C + NAD by CXD"),
     "S() >> P() @ k*(1+amount(subj_0))*(1+amount(subj_1))*(1+amount(subj_2))"
     "*(1+amount(obj_from_1_0))*(1+amount(obj_to_1_0))", (),
     r"given how much NAD.? and NAD.? there is, .*rows \['c'\] change nothing else"),
    # An enzyme works by its complex, whatever frees its partner by taking it away.
    *[((*_ES, *more), "S() >> P() @ k*(1+amount(subj_0))*(1+amount(subj_5))"
       "/(1+amount(obj_from_0_4))", (), {"activated_by": ["E2", "X"], "inhibited_by": ["K"]})
      for more in ((), ("h: EK -> K",))],
    (_KSR1, "MAPK1(T185='u',map2k1=None) >> MAPK1(T185='p',map2k1=None) @ k*(1+amount(subj_0))"
     "/(1+amount(members_0_4))/(1+amount(subj_5))", (),
     {"activated_by": ["MAP2K2"], "inhibited_by": ["KSR1", "STUB1"]}),
    # A complex is signed alike whatever row makes its partner.
    *[((*more, *_SHC1), f"{_TO_SHC1}*(1+amount(enz))/(1+amount(subj_{len(more)}))"
       f"*(1+amount(members_1_{1 + len(more)}))" + "*(1+amount(subj_0))" * len(more),
       ("z: STUB1 binds PPP2CA",), {"inhibited_by": ["SHC1"], "modulated_by": ["PPP2CA"] * 2})
      for more in ((), ("a: PRESTUB1 -> STUB1 by MAP2K1",))],
    # One leaves the shares of a given amount as they are where it turns all of that, and no other
    # partner the forms compete for.
    (("a: CDK2{!CCNE1, ~CDKN1B} phosphorylates RB1 at S807", "b: CCNE1 binds CDK2",
      "c: CDKN1B binds CDK2", "d: CDK2{!CDKN1B} -> CDK2{~CDKN1B} + CDKN1B",
      "e: CDK2{!CCNE1} -> CDK2{~CCNE1} + CCNE1"),
     "RB1(S807='u') >> RB1(S807='p') @ k*(1+amount(obj_to_0_3))*(1+amount(members_0_1))"
     "/(1+amount(members_0_2))", (), {"activated_by": ["CCNE1"]}),
    (("a: RAF1{~PEBP1, ~YWHAZ} phosphorylates MAP2K1 at S218",
      "f: RAF1{~YWHAZ} phosphorylates MAP2K1 at S218", "b: YWHAZ binds RAF1",
      "d: PEBP1 binds RAF1"),
     f"{_TO_MAP2K1}*(1+amount(enz_1))*(1+amount(members_0_2))/(1+amount(members_0_3))", (),
     {"activated_by": ["YWHAZ"], "inhibited_by": ["PEBP1"]}),
    (("k: AKT1 phosphorylates RAF1 at S259", "p: PPP2CA dephosphorylates RAF1 at S259",
      "s: SRC phosphorylates RAF1 at Y341", "q: PTPN1 dephosphorylates RAF1 at Y341",
      "a: RAF1{-pS259} phosphorylates MAP2K1 at S218",
      "c: RAF1{pS259, pY341} phosphorylates MAP2K1 at S218"),
     f"{_TO_MAP2K1}*(1+amount(enz_5))/(1+amount(enz_0))*(1+amount(enz_1))/(1+amount(enz_2))"
     "*(1+amount(enz_3))",
     ("zz: AKT1 phosphorylates RAF1 at S259", "zy: SRC phosphorylates RAF1 at Y341"),
     {"activated_by": ["PPP2CA", "PTPN1", "RAF1"], "inhibited_by": ["AKT1", "SRC"]}),
    # A state no row turns is a part of each form alike.
    *[((f"a: RAF1{{{of}~PEBP1}} phosphorylates MAP2K1 at S218", "b: PEBP1 binds RAF1",
        "c: RAF1{!PEBP1} -> RAF1{~PEBP1} + PEBP1 by PRKCA"),
       f"{_TO_MAP2K1}*(1+amount(obj_to_0_2))/(1+amount(members_0_1))*(1+amount(subj))", (),
       r"given how much .*RAF1\{~PEBP1\}.* there is, .*rows \['b', 'c'\] change nothing else")
      for of in ("", "pY341, ")],
    # However fast a row turning such forms is, what else turns them, on nothing it leads to, keeps
    # their shares: its partner marked, or made and lost, by it, with a cofactor, and the other way.
    *[(tuple(rows), f"{_TO_MAP2K1}*amount(enz_{len(rows) - 1})/(1+amount(subj_{len(rows) - 2}))"
       f"*(1+amount({of}))", seeds,
       f"given how much .*rows {re.escape(str([*names]))} change nothing else")
      for of, names, seeds, *rows in (
        ("enz_1", "pk", (), "p: PEBP1{-pS153} binds RAF1", "k: PRKCA phosphorylates PEBP1 at S153",
         _RAF1[1], "r: RAF1{~PEBP1} phosphorylates MAP2K1 at S218"),
        ("subj_1", "pmq", (), "p: PEBP1 binds RAF1", "m: MDM2 decreases PEBP1",
         "q: PEBP1 is produced", _RAF1[1], "r: RAF1{~PEBP1} phosphorylates MAP2K1 at S218"),
        ("enz_0", "p", (), "p: PRKACA phosphorylates RAF1 at S259", _RAF1[1],
         "r: RAF1{-pS259} phosphorylates MAP2K1 at S218"),
        ("subj_0", "p", (), "p: RAF1{-pS259} + ATP -> RAF1{pS259} + ADP by PRKACA", _RAF1[1],
         "r: RAF1{-pS259} phosphorylates MAP2K1 at S218"),
        ("enz_0", "p", ("o: PAK1 phosphorylates RAF1 at S338",),
         "p: PAK1 phosphorylates RAF1 at S338", _RAF1[1],
         "r: RAF1{pS338} phosphorylates MAP2K1 at S218"),
        ("members_0_0", "p", ("o: KSR1 binds RAF1",), "p: KSR1 binds RAF1", _RAF1[1],
         "r: RAF1{!KSR1} phosphorylates MAP2K1 at S218"))],
    # An amount with no form of its own comes in as each that tells it from the others, and the
    # slowest product is told with all that comes in, whatever a state is called.
    *[((f"a: E{{{on}}} phosphorylates S at S9", f"b: E{{{off}}} phosphorylates S at S9",
        "t: E{pT2} phosphorylates S at S9", f"g: E{{{on}, pT2}} phosphorylates S at S9",
        "k: K phosphorylates E at T2", f"n: N {turns} E at S1"),
       "S(S9='u') >> S(S9='p') @ k*(amount(enz_0)+amount(enz_1)+amount(enz_2))*(1+amount(enz_4))"
       "*(1+amount(enz_5))",
       ("o: J phosphorylates E at S1", "u: J phosphorylates E at T2"), {"modulated_by": ["E", "K"]})
      for on, off, turns in (("pS1", "-pS1", "phosphorylates"),
                             ("-pS1", "pS1", "dephosphorylates"))],
    *[(("a: S -> P + Q by E", f"b: Q -> X{{{on}}} by F", f"c: Q -> X{{{off}}} by G",
        f"d: P + X{{{off}}} -> PX by H", f"e: PX -> X{{{on}}} by K", "x: X inhibits F"),
       "S() >> P() + Q() @ k*amount(subj_5)/((1+amount(subj_1))*(1+amount(subj_2))"
       "*(1+amount(subj_3))*(1+amount(subj_4)))", (),
       {"modulated_by": ["F", "K", "X"], "inhibited_by": ["G", "H"]})
      for on, off in (("pS1", "-pS1"), ("-pS1", "pS1"))],
    # A molecule marking its own kind is a catalyst there, in no form more than in another.
    ((*_MAPK1[:1], _MAPK1[1].replace("{}", ""), _MAPK1[2], "d: MAPK1 phosphorylates MAPK1 at Y187"),
     "MAPK1(Y187='u') >> MAPK1(Y187='p') @ k*amount(enz_0)/(1+amount(enz_1))", (),
     {"activated_by": ["MAP2K1"], "inhibited_by": ["DUSP6"]}),
    # One made bound to another makes that too.
    (("j: J increases E{!X}", "u: E{!X} -> E{~X} + X{~E}", "i: I phosphorylates X at S1",
      "s: S -> T by X{~E, -pS1}", "d: E is degraded", "x: X is degraded"),
     "S() >> T() @ k*amount(subj_0)/(1+amount(enz))", (), r"`X\{-pS1, !E\}`"),
    # A complex written by its bond is given as that, read alone.
    (_YWHAZ, f"{_TO_MAP2K1}*(1+amount(subj))*(1+amount(enz_2))*(1+amount(enz_4))*(1+amount(enz_3))",
     ("zz: YWHAZ binds RAF1", "zy: PAK1 phosphorylates RAF1 at S338"),
     {"modulated_by": ["PRKCA", "PAK1", "RAF1", "PPP5C"]}),
    (("a: RPTOR binds MTOR", "b: MTOR{!RPTOR} -> MTOR{~RPTOR} + RPTOR by X",
      "c: MTOR{!RPTOR} phosphorylates RPS6KB1 at T389"),
     "RPS6KB1(T389='u') >> RPS6KB1(T389='p') @ k*(1+amount(obj_from_0_1))/(1+amount(subj))",
     ("zz: RPTOR binds MTOR",),
     r"given how much MTOR\{!RPTOR\} there is, .*rows \['a', 'b'\] change nothing else"),
]]


@pytest.mark.parametrize("rows, scheme, apart, seeds, verdict, whole", _CORPUS)
def test_a_chain_answers_alike_however_it_is_told(rows, scheme, apart, seeds, verdict, whole):
    """With the kinds of its inputs, or, where ``verdict`` is a text, refused so; and neither the
    order of its rows, nor how its scheme spells a role, nor a comment, is any of what it says."""
    told = _otherwise(rows, scheme)
    if not isinstance(verdict, dict):
        with pytest.raises((MechanismError, ModelUpdateError), match=verdict):
            _under(rows, scheme, apart, seeds)
        with pytest.raises((MechanismError, ModelUpdateError)):
            _under(*told, apart, seeds)
        return
    end, other = _under(rows, scheme, apart, seeds), _under(*told, apart, seeds)
    kinds = _kinds(end)
    assert (kinds if whole else {kind: [x for x in kinds.get(kind, ()) if x in of]
                                 for kind, of in verdict.items()}) == verdict
    assert all(of.startswith("modulated_by") for of in end.derived)
    claims, others = ({(kind, Agent._from_json(a).matches_key(), e.derived.get(f"{kind}_{i}"))
                       for kind, given in e.implied.items() for i, a in enumerate(given)}
                      for e in (end, other))
    assert claims == others


def _in_rows(row: str, n: int) -> list[str]:
    """The conversion ``row`` told in ``n``, its enzyme taken by the first and given back by the
    last, by complexes no other row names."""
    name, takes, makes, by = re.fullmatch(r"(\w+): (.+) -> (.+) by (\w+)", row).groups()
    first, *rest = takes.split(" + ")
    return {1: [row],
            2: [f"{name}: {by} + {takes} -> QX", f"qx: QX -> {by} + {makes}"],
            3: [f"{name}: {by} + {first} -> QY", f"qy: {' + '.join(['QY', *rest])} -> QX",
                f"qx: QX -> {by} + {makes}"]}[n]


_PFKL = "a: F6P + ATP -> FBP + ADP by PFKL"


@pytest.mark.parametrize("rows, scheme, enzyme, sign", [
    # Its cofactor's, whatever puts that back.
    ((_PFKL, "b: CRE + ATP -> PCR + ADP by CKB"), "F6P() + ATP() >> FBP() + ADP()", "CKB", -1),
    # Making the product, using up what it is made of, and on the way there.
    (("a: DNA -> RNA by POLR2A", "b: RNA -> RNA + RNA by NS5B"), "DNA() >> RNA()", "NS5B", 1),
    (("a: GSH -> IP3 by MAP2K1", "c: GSH -> PA by RB1", "d: PA -> GSH by MDM2",
      "e: PA + GSH -> MAL"), "GSH() >> IP3()", "RB1", -1),
    (("a: PYR -> ACETATE by POXB", "b: ACETATE -> ACCOA by ACSS2",
      "c: ACETATE + ATP -> ACP + ADP by ACKA", "d: ACP -> ACCOA by PTA"), "PYR() >> ACCOA()",
     "ACKA", None),
])
def test_an_enzyme_answers_alike_in_however_many_rows_it_turns(rows, scheme, enzyme, sign):
    """Catalysing one change, by complexes of its own: itself, or what makes more or less of it."""
    said, at = {1: "activated_by", -1: "inhibited_by", None: "modulated_by"}, next(
        i for i, of in enumerate(rows) if of.endswith(f" by {enzyme}"))
    for up, way in ((None, sign), ("increases", sign), ("decreases", sign and -sign)):
        told = []
        for n in (1, 2, 3):
            its, *more = _in_rows(rows[at], n)
            over = (*rows[:at], its, *rows[at + 1:], *([f"h: HH {up} {enzyme}"] if up else ()))
            read = "*".join(f"(1+amount({'obj_from_0' if i == at and n > 1 else 'subj'}_{i}))"
                            for i, of in enumerate(over)
                            if i == (len(rows) if up else at) or i != at and " by " in of)
            makes = "degraded" if up == "increases" else "produced"
            back = [f"hl: {enzyme} is {makes}"] if up else ()
            told.append({kind: {*of} for kind, of in _kinds(_under(
                (*over, *more, *back), f"{scheme} @ k*{read}", (), ())).items()})
        assert told[0] == told[1] == told[2]
        assert ("HH" if up else enzyme) in told[0][said[way]]


@pytest.mark.parametrize("rows, scheme, enzyme, sign", [
    # One using up what the reaction makes, a by-product too, unless it gives back what that needs.
    *[(("a: GLYC + ATP -> PG3 + ADP by GLYCTK", "b: PG3 -> PG2 by PGAM1", *by,
        "f: PG3 -> SER by PHGDH", "d: SER + ADP -> PG3 + ATP by PGK1"),
       "GLYC() + ATP() >> PG2() + ADP()", "PGK1", None)
      for by in ((), ("c: PG3 -> GLYC + PI by PGP",))],
    *[(("a: S + ATP -> I + ADP by K", "b: I -> P by E", "c: I -> S + PI by D", "f: I -> Y by F",
        "d: Y + ADP -> I + Z by G"), "S() + ATP() >> P() + ADP()", of, sign)
      for of, sign in (("F", -1), ("G", None))],
    (("b: NI -> NFKB + IKBAP by IKBKB", "c: IKBAP -> IKBUB by BTRC"),
     "NI() >> NFKB() + IKBAP()", "BTRC", -1),
])
def test_what_activates_an_enzyme_has_its_sign_and_what_inhibits_it_the_other(
        rows, scheme, enzyme, sign):
    """Whatever more of the enzyme does, more of what activates it does too."""
    said = {1: "activated_by", -1: "inhibited_by", None: "modulated_by"}
    for row, way in ((None, sign), ("activates", sign), ("inhibits", sign and -sign)):
        over = (*rows, *([f"h: HH {row} {enzyme}"] if row else []))
        read = "*".join(f"(1+amount(subj_{i}))" for i, of in enumerate(over) if (
            " by " in of or of.startswith("h:")))
        kinds = _kinds(_under(over, f"{scheme} @ k*{read}", (), ()))
        assert [k for k, of in kinds.items() if ("HH" if row else enzyme) in of] == [said[way]]


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7])
def test_a_way_back_is_told_whatever_it_goes_by(n):
    """What a way back changes is its sum, however many of a molecule its steps hand on."""
    many = (" + ".join([x] * n) for x in "XY")
    end = _under(("a: S -> P by K", f"b: P -> {next(many)} by J", "c: X -> Y",
                  f"d: {next(many)} -> S"),
                 "S() >> P() @ k*amount(subj_0)/(1+amount(subj_1))", (), ())
    assert _kinds(end) == {"activated_by": ["K"], "inhibited_by": ["J"]}


@pytest.mark.parametrize("order", ["".join(x) for x in permutations("abcd")])
def test_what_is_made_anew_is_told_of_the_rows_not_their_order(order):
    """a+b changes nothing; a+c and b+d each make one Z."""
    rules = dict(a="Y -> X", b="X -> Y", c="X -> Y + Z", d="Y -> X + Z")
    net = influence.reactions(tuple(stmts_from_json([
        with_defaults(_row(f"{i}: {rules[i]}")["statement"]) for i in order])), list(order))
    assert {order[k] for k in net.row[net._anew(set(range(4)))]} == set("abcd")
