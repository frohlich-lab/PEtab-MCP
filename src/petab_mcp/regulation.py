"""Whether a chain's rate moves with each regulator it implies, as the chain's signs claim.

A regulator a chain implies ("sorafenib inhibits RAF" folded into "RAF phosphorylates MEK":
inhibited by sorafenib, :attr:`mechanisms.Emission.implied`) is a claim about the reaction of its
last row: which way the rate at which it makes its products moves as the regulator rises. That rate
is the row's net rate J (:func:`net_rate`), read off the model the rows build, BioNetGen's expansion
of every row's rules from the seeds (:func:`problem_sbml.to_antimony`), on the reactions the row's
own rules make. So it is the rate of the row as built: its own agents in the states the model gives
them, its bindings, and every species a regulator's pattern reads, however the mechanism spells
it. Two names for one agent, an agent that is also a role: each reads the same species, so each is
one amount in J.

J is the reaction's initial rate, the way an enzymologist measures inhibition: the row's
intermediates at steady state, its products absent. Which species are which is the statement's to
say (:data:`statements._REACTIONS`), not the rules': an enzyme parked in a form that makes nothing
and a product released by a reversible step sit alike, each on the right of a ``|``, and a substrate
a step back makes again looks like an intermediate. So a product is what the statement makes, or
what the row's reactions make and none uses, held at 0; a reactant is what the statement consumes,
or what the reactions use and never make; a regulator's species, and a partner's that holds no
role's agent, are held at their amounts, and read by its pattern as an amount of its own, a
product's too, or, where a scheme binds it as a molecule (``E + I <-> EI``), wherever it holds no
role's agent, free; every other species of the reactions is an intermediate (the enzyme and its
forms, ``EI`` among them). A
pattern matching every form of the enzyme reads its conserved total, held as well; one matching only
some reads an amount the steady state solves for, not one held apart from the reaction, so there is
no J. With the intermediates linear in each rate (one intermediate per step, as in every enzyme
mechanism) their steady state is one linear solve, each conserved total a name of its own (King and
Altman's), and J is a product's net rate, or a removed reactant's loss. A step into a dead end, a
step back, a branch: each moves J as it really does, which no rule on a step's own rate can say.

A direction counts as shown where sympy proves it (:func:`mechanisms._direction`) and J, read at
:data:`SAMPLES` points across its names' ranges, moves no other way (:func:`sampled`); a refusal
rests only on what is shown so.
"""

from __future__ import annotations

import logging
import random
import re
from collections.abc import Collection
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cache
from time import monotonic

import numpy as np
import pysb
import sympy
from indra.assemblers.pysb.assembler import _n
from indra.statements import (
    Activation,
    Agent,
    BoundCondition,
    Complex,
    Conversion,
    DecreaseAmount,
    IncreaseAmount,
    Inhibition,
    Modification,
    RegulateActivity,
    modclass_to_inverse,
)
from pysb.core import time
from sympy.core.relational import Relational

from .errors import MechanismError
from .statements import JOIN, REGULATOR_NAME, REGULATORS, named_agents

logger = logging.getLogger(__name__)

#: The most terms the intermediates' steady state may have (:func:`_arborescences`): a row past it
#: has no net rate to read.
NET_TERMS = 400

#: The most intermediates and steps a row may have for its steady state to be solved for.
NET_FORMS, NET_STEPS = 16, 64

#: Seconds a row's regulators are signed in, at most: past it, one not yet signed is not shown.
ROW_SECONDS = 30.0

#: How many points :func:`sampled` reads J at.
SAMPLES = 256

#: An observable a row's rate reads an implied regulator by: named after its kind and position
#: (``r1_r2_inhibited_by_0``, ``r1_r2_rate0_0_amount0_inhibited_by_1``).
_READ = re.compile(rf"_({REGULATOR_NAME.pattern})$")

#: ``time``, never negative.
TIME = sympy.Symbol("time", nonnegative=True)


@dataclass(frozen=True)
class NetRate:
    """A row's net rate J and, for each regulator its chain implies (by kind and position,
    ``inhibited_by_0``), the amounts in J its pattern reads: none where nothing in the model forms
    it."""

    value: sympy.Expr
    regulators: dict[str, tuple[sympy.Symbol, ...]]
    #: J over its steps' coefficients, each a name of its own, and what each name is: the small
    #: form :func:`_through_steps` signs J by.
    over_steps: sympy.Expr | None = None
    steps: dict[sympy.Symbol, sympy.Expr] = field(default_factory=dict)
    #: Each name in J that is a parameter, and its id: what a version's table signs it by.
    parameters: dict[str, str] = field(default_factory=dict)


def position(name: str) -> str:
    """The stated position a regulator name stands for: ``inhibited_by``, the one of its kind, is
    ``inhibited_by_0``."""
    return name if name[-1].isdigit() else f"{name}_0"


def net_rate(model: pysb.Model, rules, stmt, molecules: dict | None = None,
             present: Collection[str] = ()) -> NetRate:
    """The net rate J of the row whose ``rules`` built ``stmt``, on ``model`` expanded (see the module
    docstring). ``molecules`` are the regulators its rules bind as molecules of their own
    (:attr:`mechanisms.Emission.regulator_molecules`), by stated position, each the agent stated
    (:func:`bound`). Raises :class:`MechanismError` saying why there is none: a reaction the row
    shares with another row, an intermediate meeting another in one step, a steady state too large
    or not unique, or products made at rates no constant ratio relates, two reactions rather than
    one."""

    from pysb.pattern import match_complex_pattern

    from .mechanisms import _vanishes, agent_pattern, over
    from .statements import _products, _reactants

    rules = set(rules)
    reactions = [rx for rx in model.reactions if set(rx["rule"]) & rules]
    if not reactions:
        raise MechanismError("its rules make no reaction in the model")
    if any(set(rx["rule"]) - rules for rx in reactions):
        raise MechanismError("BioNetGen merged one of its reactions with another row's")
    rep, reactions = _lumped(model, rules, stmt, reactions)

    def lumped(indices) -> set[int]:
        return {rep.get(i, i) for i in indices}

    def reads(o: pysb.Observable) -> dict[int, int]:
        """What ``o`` reads, lumped: each form's coefficient, once for its lump."""
        return {rep.get(i, i): c for c, i in zip(o.coefficients, o.species)}

    read: dict[str, set[pysb.Observable]] = {}
    for rule in (model.rules[name] for name in rules):
        for obs in _observables(rule.rate_forward) | _observables(rule.rate_reverse):
            if found := _READ.search(obs.name):
                read.setdefault(position(found.group(1)), set()).add(obs)
    made = {i for rx in reactions for i in rx["products"]}
    used = {i for rx in reactions for i in rx["reactants"]}
    observed = {i for rate in _all_observables(model, rules) for i in lumped(rate.species)}
    # A molecule ``present`` (a written step's subject) is one of the reaction's own, held at its
    # conserved total, the forms other inputs bind it in solved (a drug sequestering the kinase).
    steps = {s: molecules[s] for s in present}
    roles = {_n(agent.name) for agent in [*stmt.real_agent_list(), *steps.values()]}

    def apart(i: int) -> bool:
        """Whether species ``i`` holds none of the statement's agents."""
        return not {mp.monomer.name for mp in model.species[i].monomer_patterns} & roles

    # A regulator the rules bind is read where it holds none of the statement's agents, free, at
    # its amount as a ligand is; bound to the enzyme it is one of the enzyme's forms.
    binding = {
        s: {i for i in lumped(_containing(model, [agent])) & (made | used | observed) if apart(i)}
        for s, agent in (molecules or {}).items()
    }
    regulator_species = {
        i for observables in read.values() for o in observables for i in lumped(o.species)
    } | {i for found in binding.values() for i in found}

    effects = {rep.get(i, i): e for i, e in _effects(model, stmt).items()}
    # Else what the reactions make and never use, if it holds a statement's agent: another
    # step's product (an activated catalyst) is no product of this reaction.
    products = {i for i, e in effects.items() if e > 0} | {
        i for i in made - used if not apart(i)}
    # A reactant a step back makes again (`obj_to >> obj_from`) is still the statement's; of the
    # forms an agent written without states matches, those the row makes are on the way (`S` of
    # "E3 decreases S", ubiquitinated before it is degraded).
    stated = set()
    for agent in _reactants(stmt):
        found = lumped(_containing(model, [agent], alone=True))
        stated |= found - made if len(found) > 1 and found - made else found
    # Else what the reactions use and never make, however their lines are written, but a form of
    # a molecule the reaction holds without taking it (MEK, as RAF first finds it): solved.
    held_only = roles - {_n(a.name) for a in _reactants(stmt)}
    reactants = (stated | {i for i in used - made if apart(i) or not {
        mp.monomer.name for mp in model.species[i].monomer_patterns} & held_only}) - products
    # A partner of no role's agent (the `C` of `E{~C}`, binding the enzyme) is a ligand, held at
    # its amount as a regulator is; the intermediates are the forms of the statement's agents.
    ligands = {i for i in made & used if apart(i)}
    # A form the row makes and uses on its way (its enzyme, a complex of its own) stays an
    # intermediate though a regulator's pattern matches it: held, it would freeze that form.
    own = (made & used) - products - reactants - ligands
    intermediates = sorted(
        own | ((made | used) - products - reactants - regulator_species - ligands)
    )
    within = sympy.Matrix([
        [rx["products"].count(i) - rx["reactants"].count(i) for rx in reactions]
        for i in intermediates
    ]) if intermediates else sympy.zeros(0, len(reactions))
    conserved = within.T.nullspace() if intermediates else []
    totals = [sympy.Symbol(f"total{k}", positive=True) for k in range(len(conserved))]
    # A regulator reads those forms at their steady state: where they make up conserved totals
    # (`MEK` of "MEK phosphorylates ERK", free and bound), those totals, held; else an amount the
    # net rate solves for, no amount held apart from the reaction, refused.
    own_reads: dict[pysb.Observable, sympy.Expr] = {}
    for stated_at, observables in sorted(read.items()):
        for o in observables:
            weights = [reads(o).get(i, 0) for i in intermediates]
            if not any(weights):
                continue
            if (total := _as_totals(weights, conserved, totals)) is None:
                inside = sorted(lumped(o.species) & own)
                raise MechanismError(_own_form(model, stated_at, observables, inside))
            own_reads[o] = total

    def held(i: int, regulator: bool) -> sympy.Symbol:
        sign = {"nonnegative": True} if regulator else {"positive": True}
        return sympy.Symbol(f"[{model.species[i]}]", **sign)

    amounts: dict[int, sympy.Expr] = {}
    for i in made | used | observed:
        if i in products:
            amounts[i] = sympy.Integer(0)
        elif i in intermediates:
            amounts[i] = sympy.Symbol(f"__x{i}")
        else:
            amounts[i] = held(i, i in regulator_species)
    regulator_amounts = {i: held(i, True) for i in regulator_species - own}
    regulator_observables = {o for observables in read.values() for o in observables}

    def value(rate, names: dict[str, sympy.Symbol]) -> sympy.Expr:
        return over(rate, {
            o.name: own_reads.get(o, 0) + sympy.Add(*(
                c * (regulator_amounts if o in regulator_observables else amounts).get(i, 0)
                for i, c in reads(o).items()
            ))
            for o in rate.atoms(pysb.Observable)
        } | {f"__s{i}": amount for i, amount in amounts.items()} | names | {time.name: TIME})

    if len(intermediates) > NET_FORMS or len(reactions) > NET_STEPS:
        raise MechanismError("its intermediates' steady state is too large to solve symbolically")
    # A removal's way back, a step that makes what it removes and leaves its intermediates as they
    # were (`None >> obj`, synthesis), is silent as a product's way back is with the product
    # absent: a regulator of synthesis is a synthesis statement's, as one of degradation is.
    removing = {i for i, e in effects.items() if e < 0} & reactants
    back = [
        bool(removing)
        and any(rx["products"].count(i) > rx["reactants"].count(i) for i in removing)
        and all(rx["products"].count(i) == rx["reactants"].count(i) for i in intermediates)
        for rx in reactions
    ]
    written = [None if b else _inlined(rx["rate"]) for rx, b in zip(reactions, back)]
    names = _named(model.parameters, [rate for rate in written if rate is not None])
    rates = [sympy.Integer(0) if rate is None else value(rate, names) for rate in written]
    involved = sorted(made | used)
    unknown = [amounts[i] for i in intermediates]
    # Linear in the intermediates: at most one among a step's reactants, and none in its rate
    # constant. Read off the network rather than expanded: expanding a large rate never ended.
    # Each step's coefficient, its intermediate apart, is solved for as a name of its own: sympy
    # cancelled the rates themselves for minutes (the review of #128 timed 400 s on two steps).
    # A form no reaction changes (the last row's catalyst beside a step's product) is its own
    # conserved total, and meets no intermediate. Where two others meet, the forms solved block by
    # block where they can be (:func:`_peeled`: MEK{pS218} before ERK's step it catalyses).
    fixed = {}
    for vector, total in zip(conserved, totals):
        at = [k for k, c in enumerate(vector) if c]
        if len(at) == 1 and not any(within.row(at[0])):
            fixed[amounts[intermediates[at[0]]]] = total / vector[at[0]]
    if any(_meets(rx, rate.xreplace(fixed), {amounts[i]: i for i in intermediates
                                              if amounts[i] not in fixed})
           for rx, rate in zip(reactions, rates)):
        fixed = _peeled(reactions, rates, intermediates, amounts, conserved, totals, fixed)
    xs, unknown = unknown, [x for x in unknown if x not in fixed]
    coefficients, opaque = {}, []
    for k, (rx, rate) in enumerate(zip(reactions, rates)):
        rate = rate.xreplace(fixed)
        inside = [amounts[i] for i in rx["reactants"] if amounts.get(i) in set(unknown)]
        if rate == 0:
            opaque.append(sympy.Integer(0))
            continue
        coefficient = rate / sympy.Mul(*inside)
        if len(inside) > 1 or coefficient.free_symbols & set(unknown):
            raise MechanismError(
                "two of its intermediates meet in one step, or one rate reads an intermediate's "
                "amount, so their steady state has no closed form"
            )
        coefficients[name := sympy.Symbol(f"__c{k}")] = coefficient
        opaque.append(name * sympy.Mul(*inside))
    if _arborescences(reactions, [i for i in intermediates if amounts[i] in set(unknown)]) > NET_TERMS:
        raise MechanismError("its intermediates' steady state is too large to solve symbolically")
    change = {i: sympy.Integer(0) for i in involved}
    for rx, rate in zip(reactions, opaque):
        for i in rx["reactants"]:
            change[i] -= rate
        for i in rx["products"]:
            change[i] += rate
    equations = [change[i] for i in intermediates if amounts[i] in set(unknown)] + [
        sum(c * x for c, x in zip(vector, xs)) - total
        for vector, total in zip(conserved, totals)
        if all(x in set(unknown) for c, x in zip(vector, xs) if c)
    ]
    solution = list(sympy.linsolve(equations, unknown))
    if unknown and (len(solution) != 1 or any(set(unknown) & v.free_symbols for v in solution[0])):
        raise MechanismError("its intermediates have no unique steady state")
    # Solved for regulators of any amount but 0, where a step only a regulator drives stops: an
    # enzyme it activates for good keeps whatever form it starts in, and J is the seed's.
    if unknown and not _unique_without(
        [e.xreplace(coefficients) for e in equations], unknown, set(regulator_amounts.values())
    ):
        raise MechanismError(
            "its intermediates have no unique steady state where a regulator is absent"
        )
    steady = dict(zip(unknown, solution[0])) if unknown else {}
    # Kept as built, its factors apart, for the sign prover; cancelled only to tell zero. A
    # regulator held at its amount moves with no reaction of the row's but the one it is.
    held_regulators = regulator_species - products - set(effects)
    over_steps = {
        i: change[i].xreplace(steady)
        for i in involved if i not in intermediates and i not in held_regulators
    }
    net = {i: rate.xreplace(coefficients) for i, rate in over_steps.items()}
    moving = {i for i, rate in net.items() if not _vanishes(rate)}
    # A stated agent is every form of it the row makes or takes, alone or in a complex (ERK
    # phosphorylated at T185, Y187 either way, bound to DUSP or not): one lump, its net rate the sum
    # over its forms.
    made_lump = lumped(_containing(model, [a for a, e in _products(stmt) if e > 0])) & set(net)
    removed_lump = lumped(_containing(model, [a for a, e in _products(stmt) if e < 0])) & set(net)
    stated = stated | (lumped(_containing(model, _reactants(stmt))) & set(net) - made_lump)
    made_now = sorted(made_lump & moving) or [i for i in sorted(products) if i in moving]
    removed = sorted(removed_lump & moving)
    regulated = {
        stated: tuple(
            regulator_amounts[i]
            for i in sorted({i for o in observables for i in lumped(o.species)} - own)
        ) + tuple(sorted(
            {t for o in observables for t in own_reads.get(o, sympy.S.Zero).free_symbols}, key=str
        ))
        for stated, observables in read.items()
    }
    for s, found in binding.items():
        regulated[s] = tuple(dict.fromkeys(
            regulated.get(s, ()) + tuple(regulator_amounts[i] for i in sorted(found))
        ))
    for s, agent in steps.items():  # every form of its molecule, as it is conserved
        pattern = pysb.ComplexPattern(agent_pattern(
            model, Agent(agent.name, mutations=agent.mutations)), None)
        weights = [match_complex_pattern(pattern, model.species[i], count=True)
                   for i in intermediates]
        found = _as_totals(weights, conserved, totals) if any(weights) else None
        # Its conserved totals; its amount where it is only read; none where the claim takes it.
        regulated[s] = tuple(sorted(found.free_symbols, key=str)) if found is not None else tuple(
            amounts[i] for i in sorted(lumped(_containing(model, [agent])) & observed - made - used))
    if not made_now and not removed:
        stated_products = {i for i, e in effects.items() if e > 0}
        making = [k for k, rx in enumerate(reactions) if set(rx["products"]) & stated_products]
        if making and all(set(reactions[k]["reactants"]) & products or _vanishes(rates[k])
                          for k in making):
            # Every step that makes a product takes one (`A + B >> 2B`) or reads its amount:
            # with its products absent the reaction does not run, and J is 0 whatever its
            # regulators.
            return NetRate(sympy.Integer(0), regulated)
        raise MechanismError("it makes nothing from its reactants alone")
    lump = made_lump if made_lump & moving else (
        removed_lump if removed_lump & moving else {made_now[0]})
    sign = 1 if lump is not removed_lump else -1
    j = sign * sympy.Add(*(net[i] for i in sorted(lump)))
    j_over_steps = sign * sympy.Add(*(over_steps[i] for i in sorted(lump)))
    if j.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
        raise MechanismError("its net rate is not finite with its products absent")
    groups = [sorted(lump), sorted((stated - removed_lump) & set(net))]
    groups += [[i] for i in sorted(moving - lump - stated)]
    for group in (g for g in groups if g and set(g) & moving):
        if not _constant(sympy.Add(*(net[i] for i in group)), j):
            raise MechanismError(
                f"it changes {', '.join(str(model.species[i]) for i in sorted(lump))} and "
                f"{', '.join(str(model.species[i]) for i in group)} at rates no constant ratio "
                "relates: two reactions, with no one net rate"
            )
    return NetRate(
        j, regulated, j_over_steps,
        {c: e for c, e in coefficients.items() if c in j_over_steps.free_symbols},
        {p.name: p.name for p in model.parameters},
    )


def _lumped(model: pysb.Model, rules: set, stmt, reactions: list) -> tuple[dict[int, int], list]:
    """The row's ``reactions`` with the forms that differ only in states of sites the row never
    reads (sites other rows set, `EGFR` phosphorylated at sites this row ignores) lumped into one,
    each lump named by its first form, and the reactions alike but for those states made one: the
    same reactions on the lumps' amounts, so its intermediates are the forms its own rules tell
    apart. Checked at a point where each form has an amount of its own; where the lumped reactions'
    rates do not add up to the forms' (a rate reading such a site after all), none are lumped."""
    from .mechanisms import agent_pattern
    from .statements import _products, _reactants

    seen: set[tuple[str, str]] = set()

    def note(pattern) -> None:
        if isinstance(pattern, pysb.MonomerPattern):
            seen.update((pattern.monomer.name, site) for site in pattern.site_conditions)
        elif isinstance(pattern, pysb.ComplexPattern):
            for mp in pattern.monomer_patterns:
                note(mp)
        elif isinstance(pattern, pysb.ReactionPattern):
            for cp in pattern.complex_patterns:
                note(cp)

    for name in rules:
        note(model.rules[name].reactant_pattern)
        note(model.rules[name].product_pattern)
    observables = _all_observables(model, rules)
    for o in observables:
        note(o.reaction_pattern)
    for agent in [*_reactants(stmt), *(a for a, _ in _products(stmt))]:
        try:
            for mp in agent_pattern(model, agent):
                note(mp)
        except (MechanismError, KeyError):  # an agent the model never forms
            continue

    involved = sorted({i for rx in reactions for i in (*rx["reactants"], *rx["products"])}
                      | {i for o in observables for i in o.species})
    groups: dict[str, list[int]] = {}
    for i in involved:
        kept = [
            pysb.MonomerPattern(mp.monomer, {
                site: c for site, c in mp.site_conditions.items()
                if (mp.monomer.name, site) in seen or not isinstance(c, str)
            }, mp.compartment)
            for mp in model.species[i].monomer_patterns
        ]
        groups.setdefault(str(pysb.ComplexPattern(kept, None)), []).append(i)
    if all(len(g) == 1 for g in groups.values()):
        return {}, reactions
    rep = {i: g[0] for g in groups.values() for i in g}
    if any(len({c for c, i in zip(o.coefficients, o.species) if rep[i] == r}) > 1
           or {i for i in involved if rep[i] == r} - set(o.species)
           for o in observables for r in {rep[i] for i in o.species}):
        return {}, reactions  # an observable reading some forms of a lump only
    alike: dict[tuple, list] = {}
    for rx in reactions:
        key = (rx["rule"], rx["reverse"], tuple(sorted(rep[i] for i in rx["reactants"])),
               tuple(sorted(rep[i] for i in rx["products"])))
        alike.setdefault(key, []).append(rx)
    to_lump = {sympy.Symbol(f"__s{i}"): sympy.Symbol(f"__s{rep[i]}") for i in involved}
    generator = random.Random(0)
    point = {sympy.Symbol(f"__s{i}"): generator.uniform(0.5, 2) for i in involved}
    lumped_point = dict.fromkeys(set(to_lump.values()), 0.0)
    for i in involved:
        lumped_point[to_lump[sympy.Symbol(f"__s{i}")]] += point[sympy.Symbol(f"__s{i}")]
    values = {p: generator.uniform(0.5, 2) for p in model.parameters} | {
        time: generator.uniform(0.5, 2)}
    # Each observable's and expression's value, once for the forms and once for the lumps.
    numbers = []
    for lumps in (False, True):
        known = dict(values)
        for o in model.observables:
            pairs = ({rep.get(i, i): c for c, i in zip(o.coefficients, o.species)}.items() if lumps
                     else zip(o.species, o.coefficients))
            known[o] = sum(c * (lumped_point.get(sympy.Symbol(f"__s{i}"), 0.0) if lumps
                                else point.get(sympy.Symbol(f"__s{i}"), 0.0)) for i, c in pairs)
        for e in model.expressions:
            known[e] = e.expand_expr().xreplace(known)
        numbers.append(known | (lumped_point if lumps else point))

    def at(rate, lumps: bool) -> complex:
        rate = sympy.sympify(rate)
        rate = rate.xreplace(to_lump) if lumps else rate
        return complex(sympy.sympify(rate.xreplace(numbers[lumps])).evalf())

    out = []
    for (rule, reverse, reactants, products), members in alike.items():
        whole = sum(at(rx["rate"], False) for rx in members)
        one = at(members[0]["rate"], True)
        if not (abs(whole - one) <= 1e-9 * max(abs(whole), abs(one))):
            return {}, reactions
        out.append({"rule": rule, "reverse": reverse, "reactants": reactants, "products": products,
                    "rate": members[0]["rate"].xreplace(to_lump)})
    return rep, out


def _as_totals(weights: list, conserved: list, totals: list) -> sympy.Expr | None:
    """The amount ``weights`` (over the intermediates) reads at steady state, where it is a sum
    of conserved ``totals`` with no negative weight; ``None`` otherwise."""
    if not conserved:
        return None
    try:
        solution, _ = sympy.Matrix.hstack(*conserved).gauss_jordan_solve(sympy.Matrix(weights))
    except ValueError:  # no sum of them
        return None
    if any(x.is_negative is not False for x in solution):
        return None
    return sympy.Add(*(x * t for x, t in zip(solution, totals)))


def _own_form(model: pysb.Model, stated_at: str, observables, inside: list[int]) -> str:
    """Why a regulator whose pattern matches forms of the row's own (``inside``) but no total of
    them gives no net rate, and how to state one that does."""
    mine = {mp.monomer.name for o in observables for cp in o.reaction_pattern.complex_patterns
            for mp in cp.monomer_patterns}
    partners = sorted({mp.monomer.name for i in inside for mp in model.species[i].monomer_patterns}
                      - mine)
    alone = any(len(model.species[i].monomer_patterns) == 1 for i in inside)
    hint = (
        "the input's agent with no state or bond, every form of it" if alone or not partners
        else f"write on it the bond it lacks there (`~{partners[0]}`, not bound to {partners[0]})"
    )
    return (
        f"the regulator implied at `{stated_at}` reads "
        f"{', '.join(str(model.species[i]) for i in inside)}, a form this row makes and uses on "
        "its way, which the net rate solves for rather than holds: a regulator reads an amount "
        "held apart from the reaction, or a total the row's steps conserve (its enzyme, free and "
        f"bound), so read one that reads either ({hint})"
    )


def _containing(model: pysb.Model, agents, alone: bool = False) -> set[int]:
    """The species holding one of ``agents``, alone or with partners
    (:class:`pysb.pattern.SpeciesPatternMatcher`); ``alone``, those that are one exactly, its
    molecules and no more."""
    from pysb.pattern import SpeciesPatternMatcher

    from .mechanisms import agent_pattern

    found, matcher = set(), SpeciesPatternMatcher(model) if model.species else None
    for agent in agents if matcher else ():
        try:
            pattern = pysb.ComplexPattern(agent_pattern(model, agent), None)
        except (MechanismError, KeyError):  # an agent the model never forms
            continue
        found |= {i for i in matcher.match(pattern, index=True) if not alone
                  or len(model.species[i].monomer_patterns) == len(pattern.monomer_patterns)}
    return found


def _effects(model: pysb.Model, stmt) -> dict[int, int]:
    """The species ``stmt`` makes, each ``1``, or takes away, ``-1`` (:func:`statements._products`)."""
    from .statements import _products

    effects = {i: effect for agent, effect in _products(stmt)
               for i in _containing(model, [agent], alone=True)}
    if isinstance(stmt, Complex):
        # Its members joined in one complex, in a chain or around one of them alike.
        members = sorted(_n(m.name) for m in stmt.members)
        effects |= {
            i: 1 for i, species in enumerate(model.species)
            if sorted(mp.monomer.name for mp in species.monomer_patterns) == members
        }
    return effects


def _claim(model: pysb.Model, stmt) -> dict[int, int]:
    """What ``stmt`` changes, as its net rate reads it: each species holding an agent it makes,
    by how many of it (:func:`pysb.pattern.match_complex_pattern`, a homodimer two), or takes
    away, negative, alone or in a complex, its members joined (:func:`_effects`)."""
    from pysb.pattern import match_complex_pattern

    from .mechanisms import agent_pattern
    from .statements import _products

    out = {}
    for a, e in _products(stmt):
        found = _containing(model, [a])
        pattern = pysb.ComplexPattern(agent_pattern(model, a), None) if found else None
        out |= {i: e * match_complex_pattern(pattern, model.species[i], count=True)
                for i in found}
    return out | _effects(model, stmt)


def _runs(rx: dict, claim: dict[int, int]) -> set[int]:
    """The way reaction ``rx`` runs ``claim`` (:func:`_claim`), by the net count of molecules it
    makes as the claim does: ``{1}``, ``{-1}`` back, empty where it changes none."""
    net = sum((rx["products"].count(i) - rx["reactants"].count(i)) * e for i, e in claim.items())
    return {1 if net > 0 else -1} if net else set()


def _meets(rx: dict, rate: sympy.Expr, unknown: dict[sympy.Symbol, int]) -> bool:
    """Whether reaction ``rx``'s ``rate`` is not linear in the ``unknown`` amounts (each to its
    species): two among its reactants, or one read in its rate constant."""
    inside = [x for x, i in unknown.items() for _ in range(rx["reactants"].count(i))]
    return len(inside) > 1 or bool(
        (rate / sympy.Mul(*inside)).free_symbols & set(unknown)) if rate != 0 else False


def _peeled(reactions, rates, intermediates, amounts, conserved, totals, solved: dict) -> dict:
    """``solved`` (an intermediate's amount to its steady state) with each block of the others
    solved before the blocks that read it: the forms a reaction changes together are a block,
    solved where every reaction changing it is linear in it and reads no block still unsolved
    (RAF's product MEK{pS218}, which ERK's step only catalyses), its steady state put into the
    rates of the blocks after it, block by block, as each step's coefficient is solved for."""
    x = {i: amounts[i] for i in intermediates}
    left = [i for i in intermediates if x[i] not in solved]
    block = {i: frozenset({i}) for i in left}
    for rx in reactions:
        changed = [i for i in left if rx["products"].count(i) != rx["reactants"].count(i)]
        merged = frozenset().union(*(block[i] for i in changed))
        for i in merged:
            block[i] = merged
    solved, blocks, grew = dict(solved), set(block.values()), True
    while grew:
        grew = False
        for forms in [b for b in blocks if x[next(iter(b))] not in solved]:
            mine = {x[i]: i for i in forms}
            others = {x[i] for i in left if x[i] not in solved} - set(mine)
            steps = [(rx, rate.xreplace(solved)) for rx, rate in zip(reactions, rates)
                     if any(rx["products"].count(i) != rx["reactants"].count(i) for i in forms)]
            if any(rate.free_symbols & others or _meets(rx, rate, mine) for rx, rate in steps):
                continue
            names, change = {}, dict.fromkeys(forms, sympy.Integer(0))
            for k, (rx, rate) in enumerate(steps):
                inside = [x[i] for i in rx["reactants"] if i in forms]
                names[name := sympy.Symbol(f"__b{k}")] = rate / sympy.Mul(*inside)
                for i in forms:
                    change[i] += (rx["products"].count(i) - rx["reactants"].count(i)) * (
                        name * sympy.Mul(*inside))
            order = sorted(mine, key=str)
            solution = list(sympy.linsolve(list(change.values()) + [
                sum(c * x[i] for c, i in zip(vector, intermediates) if c) - total
                for vector, total in zip(conserved, totals)
                if any(vector) and all(i in forms for c, i in zip(vector, intermediates) if c)
            ], order))
            if len(solution) == 1 and not set(order) & set().union(
                    *(v.free_symbols for v in solution[0])):
                solved |= {s: v.xreplace(names) for s, v in zip(order, solution[0])}
                grew = True
    return solved


def _arborescences(reactions, intermediates) -> int:
    """How many terms the intermediates' steady state has, by King and Altman's count: the trees
    of steps that reach each intermediate from all the others, counted by the matrix-tree theorem
    on the steps from one intermediate to another. What the solve costs grows with it, the
    expression past any bound (six enzyme forms all joined took over 15 minutes)."""
    index = {i: k for k, i in enumerate(intermediates)}
    laplacian = np.zeros((len(index), len(index)))
    group = list(range(len(index)))

    def find(k: int) -> int:
        while group[k] != k:
            k = group[k]
        return k

    for rx in reactions:
        before = [index[i] for i in rx["reactants"] if i in index]
        for b in before:
            for a in (index[i] for i in rx["products"] if i in index):
                if a != b:
                    laplacian[b, b] += 1
                    laplacian[b, a] -= 1
                    group[find(a)] = find(b)
    total = 0
    for root in range(len(index)):
        rest = [k for k in range(len(index)) if k != root and find(k) == find(root)]
        total += round(abs(np.linalg.det(laplacian[np.ix_(rest, rest)]))) if rest else 1
    return total


def _unique_without(equations, unknown, regulators) -> bool:
    """Whether ``equations``, linear in ``unknown``, still fix them with every one of
    ``regulators`` at 0, read at a point of positive values of every other name."""
    matrix, _ = sympy.linear_eq_to_matrix(equations, unknown)
    absent = matrix.xreplace({r: 0 for r in regulators})
    draw = random.Random(0)
    point = {s: 10 ** draw.uniform(-1, 1) for s in absent.free_symbols}
    values = np.array(absent.xreplace(point).evalf(), dtype=float)
    return np.linalg.matrix_rank(values) == len(unknown)


def _inlined(rate: sympy.Expr) -> sympy.Expr:
    """``rate`` with each expression it reads written out, every comparison kept as written
    (:func:`mechanisms.over`)."""
    from .mechanisms import over

    while expressions := rate.atoms(pysb.Expression):
        rate = over(rate, {e.name: e.expr for e in expressions})
    return rate


def _named(parameters, rates) -> dict[str, sympy.Symbol]:
    """Each of ``parameters`` by name, as the name J reads it by: positive, or never negative where
    a comparison in ``rates`` reads it. A gate (``piecewise(0, ko > 0, 1)``) is on only where a
    condition sets ``ko`` to 0, so its comparison is no more decided by a sympy step that rebuilds
    it (a derivative, a ``piecewise`` put back together) than by the rate as written."""
    compared = {s.name for rate in rates for c in rate.atoms(Relational) for s in c.free_symbols}
    return {
        p.name: sympy.Symbol(p.name, **{"nonnegative" if p.name in compared else "positive": True})
        for p in parameters
    }


def _observables(rate) -> set[pysb.Observable]:
    """Every observable ``rate`` (a parameter, an expression, or None) reads, through the expressions
    it reads."""
    found, todo = set(), [rate] if isinstance(rate, pysb.Expression) else []
    while todo:
        for atom in todo.pop().expr.atoms(pysb.Observable, pysb.Expression):
            if isinstance(atom, pysb.Observable):
                found.add(atom)
            else:
                todo.append(atom)
    return found


def _all_observables(model: pysb.Model, rules) -> set[pysb.Observable]:
    return {
        o for name in rules
        for o in _observables(model.rules[name].rate_forward)
        | _observables(model.rules[name].rate_reverse)
    }


def _constant(part: sympy.Expr, whole: sympy.Expr) -> bool:
    """Whether ``part`` is ``whole`` times one number for every value of their names, by their
    values at eight points of positive ones drawn apart for each name, so a ratio of differences of
    names (``exp(a - b)``) is not read at points where they agree; a point where ``whole`` is 0 (a
    piecewise branch) says so only of ``part`` there. Cancelling the ratio to lowest terms took
    seconds on a large rate. Eight float points and a 1e-9 relative tolerance decide, so a ratio
    nearly but not exactly constant passes; only whether a row is one reaction rests on it (the
    two-reactions refusal), never a sign."""
    names = sorted(part.free_symbols | whole.free_symbols, key=str)
    if not names:
        return True
    draw = random.Random(0)
    ratios = []
    for _ in range(8):
        point = {s: 10 ** draw.uniform(-1, 1) for s in names}
        p, w = complex(part.evalf(subs=point)), complex(whole.evalf(subs=point))
        if p != p or w != w:
            return False
        if abs(w) <= 1e-300:
            if abs(p) > 1e-300:
                return False
            continue
        ratios.append(p / w)
    return all(abs(r - ratios[0]) <= 1e-9 * (1 + abs(ratios[0])) for r in ratios)


def direction(rate: NetRate, stated: str) -> int | None:
    """How J moves as the regulator at ``stated`` rises, as :func:`mechanisms._direction` shows it
    for each amount its pattern reads: ``0`` where it reads none J changes with, else the one way
    every one moves it; ``None`` where one cannot be shown or two disagree."""
    from .mechanisms import _direction

    moves = set()
    for symbol in rate.regulators.get(stated, ()):
        found = _direction(rate.value, symbol)
        moves.add(_through_steps(rate, symbol) if found is None else found)
    moves -= {0}
    if None in moves or len(moves) > 1:
        return None
    return moves.pop() if moves else 0


#: The most terms the numerator of :func:`_degree_one`'s derivative may expand to.
CHAIN_TERMS = 4096


def _degree_one(value: sympy.Expr, c: sympy.Symbol) -> int | None:
    """How ``value``, J over its steps' coefficients, moves with the coefficient ``c`` where it is
    of degree one in ``c`` above and below, as King and Altman's form of a network of single steps
    is: with ``value = (N1*c + N0)/(D1*c + D0)``, its derivative has the sign of
    ``N1*D0 - N0*D1``, expanded within :data:`CHAIN_TERMS` and signed term by term. ``None`` where
    it is not of degree one, or too large."""
    from .mechanisms import _sign, _terms, _vanishes

    if _terms(value) > CHAIN_TERMS:
        return None
    numerator, denominator = sympy.fraction(sympy.together(value))
    n1, d1 = sympy.diff(numerator, c), sympy.diff(denominator, c)
    if not (_vanishes(sympy.diff(n1, c)) and _vanishes(sympy.diff(d1, c))):
        return None
    n0, d0 = numerator.xreplace({c: 0}), denominator.xreplace({c: 0})
    if _terms(n1) * _terms(d0) + _terms(n0) * _terms(d1) > CHAIN_TERMS:
        return None
    return _sign(sympy.expand(n1 * d0 - n0 * d1))


def _through_steps(rate: NetRate, x: sympy.Symbol) -> int | None:
    """How J moves with ``x`` by the chain rule through its steps' coefficients: dJ/dx is the sum
    over the steps whose coefficient reads ``x`` of dJ/dc times dc/dx, each signed apart, J over
    its coefficients small (King and Altman's form) and each coefficient one step's rate. Shown
    where every such product has one sign; ``None`` otherwise, or where J reads ``x`` but through
    its coefficients."""
    from .mechanisms import _direction, _sign

    if rate.over_steps is None or x in rate.over_steps.free_symbols:
        return None
    signed = {}
    for c, coefficient in rate.steps.items():
        sign = _sign(coefficient)
        signed[c] = (sympy.Symbol(c.name, positive=True) if sign == 1
                     else sympy.Symbol(c.name, negative=True) if sign == -1 else c)
    over_steps = rate.over_steps.xreplace(signed)
    ways = set()
    for c, coefficient in rate.steps.items():
        if x not in coefficient.free_symbols:
            continue
        inner = _direction(coefficient, x)
        outer = _direction(over_steps, signed[c]) if inner else 0
        if inner and outer is None:
            outer = _degree_one(over_steps, signed[c])
        if inner is None or outer is None:
            return None
        ways.add(inner * outer)
    ways -= {0}
    return ways.pop() if len(ways) == 1 else (None if ways else 0)


def sampled(
    rate: NetRate,
    stated: str,
    domain: dict[str, tuple[float, float]] | None = None,
    confirm: frozenset[int] = frozenset(),
) -> set[int]:
    """The ways J moves as the regulator at ``stated`` rises a little, read at :data:`SAMPLES`
    points: ``1``, ``-1`` and ``0`` (no change, relative to J), each where some point shows it. Each
    name ranges over ``domain`` (name to ``(low, high)``, log-spaced where both are positive) or,
    lacking it, as its assumptions allow: a positive name over 1e-3 to 1e3, one never negative
    from 0 to 1e4, any other over -1e3 to 1e3. A point where J is not a finite real number reads
    nothing, nor one where J is too small for a float to tell apart from 0. A way in ``confirm``
    counts only where J, read again at those points to 50 digits, moves it too: J written as a
    difference of near-equal terms rounds to the wrong sign in floats."""
    symbols = sorted(rate.value.free_symbols, key=str)
    reads = [s for s in rate.regulators.get(stated, ()) if s in rate.value.free_symbols]
    if not reads:
        return {0}
    generator = np.random.default_rng(0)
    base = [_column(s, (domain or {}).get(s.name), generator) for s in symbols]
    f = sympy.lambdify(symbols, rate.value, "numpy")

    def at(columns) -> np.ndarray:
        with np.errstate(all="ignore"):
            try:
                out = np.asarray(f(*columns), dtype=complex) * np.ones(SAMPLES)
            except (ZeroDivisionError, OverflowError, ValueError, TypeError):
                return np.full(SAMPLES, np.nan, dtype=complex)
        return out

    j0 = at(base)
    found: set[int] = set()
    for symbol in reads:
        k = symbols.index(symbol)
        moved = list(base)
        moved[k] = base[k] + 1e-6 * np.maximum(np.abs(base[k]), 1.0)
        j1 = at(moved)
        real = (
            np.isfinite(j0) & np.isfinite(j1)
            & (np.abs(j0.imag) <= 1e-12 * np.maximum(1, np.abs(j0.real)))
            & (np.abs(j1.imag) <= 1e-12 * np.maximum(1, np.abs(j1.real)))
            # Where J underflows, what is left of it is rounding.
            & (np.maximum(np.abs(j0.real), np.abs(j1.real)) > 1e-250)
        )
        step, scale = (j1 - j0).real[real], 1e-10 * np.abs(j0.real[real])
        at_points = np.flatnonzero(real)
        for way, where in ((1, step > scale), (-1, step < -scale), (0, np.abs(step) <= scale)):
            hits = at_points[where]
            if way in confirm:
                hits = [h for h in hits[:8] if _precise_way(rate.value, symbols, base, moved, h) == way]
            if len(hits):
                found.add(way)
    return found


def _precise_way(value: sympy.Expr, symbols, base, moved, h: int) -> int:
    """How ``value`` moves from point ``h`` of ``base`` to that of ``moved``, read to 50 digits."""
    before = value.evalf(50, subs={s: base[k][h] for k, s in enumerate(symbols)})
    after = value.evalf(50, subs={s: moved[k][h] for k, s in enumerate(symbols)})
    change = complex(after - before)
    if change != change or abs(change.imag) > 1e-30 * (1 + abs(complex(before))):
        return 0
    if abs(change.real) <= 1e-30 * (1 + abs(complex(before))):
        return 0
    return 1 if change.real > 0 else -1


def _column(symbol: sympy.Symbol, bounds, generator) -> np.ndarray:
    """:data:`SAMPLES` values of ``symbol``, its bounds' ends among them."""
    if bounds is not None:
        low, high = (float(b) for b in bounds)
        ends = np.array([low, high])
        if low > 0 and np.isfinite(high):
            inner = 10 ** generator.uniform(np.log10(low), np.log10(high), SAMPLES - 2)
        else:
            low, high = max(low, -1e6), min(high, 1e6)
            inner = generator.uniform(low, high, SAMPLES - 2)
        return generator.permutation(np.concatenate([ends.clip(-1e6, 1e6), inner]))
    if symbol.is_positive:
        return 10 ** generator.uniform(-3, 3, SAMPLES)
    if symbol.is_nonnegative:
        values = 10 ** generator.uniform(-3, 4, SAMPLES)
        values[: SAMPLES // 10] = 0.0
        return generator.permutation(values)
    return generator.uniform(-1e3, 1e3, SAMPLES)


def shown(rate: NetRate, stated: str, domain=None) -> int | None:
    """How J moves as the regulator at ``stated`` rises, where sympy proves it and no point of
    :func:`sampled` reads against it: ``1``, ``-1``, ``0``; ``None`` where either fails. A proof the
    points contradict is logged: the prover or the names' ranges are wrong somewhere."""
    proven = direction(rate, stated)
    if proven is None:
        return None
    seen = sampled(rate, stated, domain, frozenset({1, -1} - {proven}))
    against = seen - {proven, 0} if proven else seen - {0}
    if against:
        logger.warning(
            "regulator %s: proven %s, but J moves %s at sampled points: %s",
            stated, proven, sorted(against), _short(rate.value),
        )
        return None
    return proven


#: The kind a regulator is recorded as, by the way J is shown to move with it.
RECORDED = {-1: "inhibited_by", 1: "activated_by", None: "modulated_by"}


def record(model: pysb.Model, rows: list[tuple], emissions, times=None) -> list:
    """Each row's emission with the kind its net rate shows for each regulator its chain implies
    (:attr:`mechanisms.Emission.implied`; ``derived``, where it differs from the kind implied:
    ``inhibited_by`` where J never rises with it, ``activated_by`` where it never falls,
    ``modulated_by`` where neither is shown)
    and J itself (``rate``, :func:`stored`), for :func:`resign` to sign again on a version's
    bounds. Each name ranges as its assumptions allow here: a parameter is positive, or never
    negative where a comparison reads it (:func:`_named`).

    Refused only on what is shown: a regulator J does not change with, which acts only on a step J
    cannot see (:func:`_unseen`); one nothing in the model forms is refused before
    (:func:`problem_sbml.to_antimony`). Where a row has no one net rate, each regulator is signed
    on the rates of the reactions that make it instead (:func:`_written`, kept as ``written``),
    ``modulated_by`` where they show nothing (a regulator only bound, read by no such rate, or read
    by another reaction of the row too). A rate that can go negative or pass a pole
    (:func:`_well_posed`) claims no direction: ``modulated_by``. A ``modulated_by`` that also acts
    on a step taking the product away (:func:`_consuming`) is not signed. ``rows`` are :func:`mechanisms.assemble`'s, ``model`` expanded, ``time`` over
    ``times`` (:func:`times`)."""
    readings = refuse_against_chain(model, rows, emissions, times)
    stmts = {row[2]: row[0] for row in rows}
    out = []
    for (stmt, policy, prefix, *_), emission in zip(rows, emissions):
        stated = {
            kind: [Agent._from_json(a) for a in given] for kind, given in emission.implied.items()
        }
        positions = [f"{kind}_{i}" for kind, agents in stated.items() for i in range(len(agents))]
        steps = _steps(emission, stmts)
        if not positions and not steps:
            out.append(emission)
            continue
        reaction = _reaction_of(stmt, emission, stmts)
        molecules = bound(emission, stated) | {s: c for s, (c, *_) in steps.items()}
        # The whole chain's net rate, what its steps make at steady state, every written step's
        # subject held at its total: each input signed by its total effect, and where that is
        # shown nil, by its direct effect (:func:`_direct`). A chain with no net rate claims
        # nothing: each input unsigned, and said so.
        direct = cache(lambda: _direct(model, emission, stmts, molecules, steps, prefix))
        rate = none = None
        if steps:
            chain = _reaction_of(stmt, emission, stmts, chain=True)
            try:
                rate, reaction = net_rate(model, emission.rules, chain, molecules,
                                          present=steps), chain
            except MechanismError as exc:
                none = str(exc)
            except Exception:  # noqa: BLE001 - a check that breaks claims nothing; never a crash
                logger.exception("row %r: reading its chain's net rate failed", prefix)
                none = "its net rate could not be read"
            for s, (c, want, says, taken) in steps.items():
                _signed(rate, none, direct, s, c, want, says, taken, emission, readings, times,
                        prefix)
        if not positions:
            out.append(emission)
            continue
        consumes = _consuming(model, emission, reaction, stated)
        if none is not None:
            out.append(replace(emission, derived=_unsigned(positions), rate={"none": none}))
            continue
        try:
            if rate is None:
                rate = net_rate(model, emission.rules, reaction, bound(emission, stated))
        except MechanismError as exc:
            rates, unsigned = _written(model, emission, reaction, stated)
            found = _as_written([_timed(r, times) for r in rates], positions, unsigned, prefix)
            out.append(replace(
                emission, derived=_derived(_unupgraded(found, consumes)),
                rate={"none": str(exc), "written": [stored(r) for r in rates]}
                | ({"unsigned": sorted(unsigned)} if unsigned else {})
                | ({"consumes": consumes} if consumes else {})))
            continue
        except Exception:  # noqa: BLE001 - a check that breaks claims nothing; never a crash
            logger.exception("row %r: reading its net rate failed", prefix)
            out.append(replace(emission, derived=_unsigned(positions),
                               rate={"none": "its net rate could not be read", "failed": True}))
            continue
        signed, domain = _timed(rate, times)
        ill = not _well_posed(signed.value)
        deadline = monotonic() + ROW_SECONDS
        found = {s: None if ill else _shown_safely(signed, s, prefix, domain)
                 if monotonic() < deadline else None for s in positions}
        kept = stored(rate) | ({"consumes": consumes} if consumes else {}) | (
            {"ill_posed": True} if ill else {})
        for s in (s for s, way in found.items() if way == 0):
            found[s] = _direct_found(model, direct, s, kept, times, prefix, policy, stated,
                                     emission, stmt, reaction)
        out.append(replace(emission, derived=_derived(_unupgraded(found, consumes)), rate=kept))
    return [replace(e, rate={**e.rate, "coefficients": readings[e.prefix]})
            if e.prefix in readings else e for e in out]


def _written(model: pysb.Model, emission, stmt, stated: dict) -> tuple[list[NetRate], set[str]]:
    """Where ``stmt``'s reaction has no one net rate, the rates of ``emission``'s reactions that
    make it (a product made, none taken away), each read as :func:`_reading` reads a rate, the
    species of each regulator ``stated`` (kind to agents) one amount; and the regulators a reaction
    of the row that neither makes the reaction nor takes its product away reads (a step on its way,
    a side reaction), which J would see and these rates cannot. A way back is silent, as in J, its
    product absent."""
    inputs = {f"{kind}_{i}": _containing(model, [agent], alone=True)
              for kind, agents in stated.items() for i, agent in enumerate(agents)}
    from collections import Counter

    from .mechanisms import _fits

    claim = _claim(model, stmt)
    rates, unsigned = [], set()
    for rx in (rx for rx in model.reactions if set(rx["rule"]) & set(emission.rules)):
        if -1 in (runs := _runs(rx, claim)):
            continue
        if runs and not _fits(stmt, *(Counter(mp.monomer.name for i in rx[side]
                                              for mp in model.species[i].monomer_patterns)
                                      for side in ("reactants", "products"))):
            runs = set()  # it changes the claim's form by molecules the claim does not make
        value, amounts = _reading(model, rx, inputs)
        reads = sorted(s for s, x in amounts.items() if x in value.free_symbols)
        if not runs:
            unsigned |= set(reads)
        elif reads:
            rates.append(NetRate(value, {s: (amounts[s],) for s in reads},
                                 parameters={p.name: p.name for p in model.parameters}))
    return rates, unsigned


def _reading(model: pysb.Model, rx: dict, inputs: dict[str, set[int]], mass: bool = True
             ) -> tuple[sympy.Expr, dict[str, sympy.Symbol]]:
    """Reaction ``rx``'s rate as BioNetGen wrote it, mass action in, over its species' amounts:
    each observable its sum of species (:meth:`pysb.Observable.expand_obs`), each species its own
    amount, every name as its assumptions allow (:func:`_named`), but the species of each of
    ``inputs`` (a key to its species) one amount, ``[key]``, the one returned for it. What the
    reaction takes is divided out of it: taking it moves the rate by mass action, no input's sign,
    so its coefficient alone is read; without ``mass``, so is an input it holds as a catalyst.
    Every check here reads a rate so."""
    from .mechanisms import over

    rate = _inlined(rx["rate"])
    rate = over(rate, {o.name: o.expand_obs() for o in rate.atoms(pysb.Observable)})
    for i in {i for found in inputs.values() for i in found}:
        n = rx["reactants"].count(i) - (rx["products"].count(i) if mass else 0)
        if n > 0:
            rate = rate / sympy.Symbol(f"__s{i}") ** n
    amounts = {key: sympy.Symbol(f"[{key}]", nonnegative=True) for key in inputs}
    species = {f"__s{i}": sympy.Symbol(f"[{model.species[i]}]", positive=True)
               for i in range(len(model.species))}
    species |= {f"__s{i}": amounts[key] for key, found in inputs.items() for i in found}
    return over(rate, species | _named(model.parameters, [rate]) | {time.name: TIME}), amounts


def refuse_against_chain(model: pysb.Model, rows: list[tuple], emissions, times=None
                         ) -> dict[str, list[dict]]:
    """Refuse a joint binding whose last row's reaction takes a chain subject and moves against
    the chain with it, beside what mass action does: its coefficient alone is read
    (:func:`_reading`), signed as J is (:func:`_coefficient`), ``time`` over ``times``. The net rate
    signs every other subject, by its total effect (:func:`record`). Returns each binding's
    readings, by the prefix of its row joined last, for :func:`resign` to sign again."""
    from collections import Counter

    from .constraints import _subject
    from .mechanisms import _chain_links, _fits, _signs

    stmts = {row[2]: row[0] for row in rows}
    readings: dict[str, list[dict]] = {}
    for emission in emissions:
        if not emission.joint or emission.prefix != emission.joint[-1]:
            continue
        key, binding = emission.joint, JOIN.join(emission.joint)
        over = tuple(stmts[p] for p in key)
        sign = _signs(over, *_chain_links(over))
        claim = _reaction_of(over[-1], emission, stmts)
        effects = _claim(model, claim)
        drivers = [(j, c, sign(j), _containing(model, [c], alone=True), _containing(model, [c]))
                   for j in range(len(key) - 1) if (c := _subject(over[j])) is not None]
        for rx in (rx for rx in model.reactions if set(rx["rule"]) & set(emission.rules)):
            uses, gives = (Counter(mp.monomer.name for i in rx[side]
                                   for mp in model.species[i].monomer_patterns)
                           for side in ("reactants", "products"))
            if _runs(rx, effects) != {1} or not _fits(claim, uses, gives):
                continue
            for j, agent, want, species, holding in drivers:
                if not want or not any(rx["reactants"].count(i) > rx["products"].count(i)
                                       for i in holding):
                    continue
                value, amounts = _reading(model, rx, {"c": species})
                if amounts["c"] not in value.free_symbols:
                    continue
                rate = NetRate(value, {"c": (amounts["c"],)},
                               parameters={p.name: p.name for p in model.parameters})
                reading = {
                    "rate": stored(rate), "want": want, "binding": binding,
                    "says": f"by row {key[j]!r}, {agent.name} {'raises' if want > 0 else 'lowers'} "
                            f"the reaction of row {key[-1]!r}",
                    "rule": rx["rule"][0], "agent": agent.name, "taken": True,
                }
                reading["way"] = _coefficient(*_timed(rate, times), emission.prefix)
                if reading["way"] == -want:
                    raise MechanismError(against(reading))
                if reading not in (kept := readings.setdefault(emission.prefix, [])):
                    kept.append(reading)  # one per rule, not per reaction it expands to
    return readings


def _coefficient(rate: NetRate, domain, prefix: str) -> int | None:
    """How a reading of :func:`refuse_against_chain` moves with its input: as J is shown to
    (:func:`shown`), else the one way every point :func:`sampled` reads shows (a ``piecewise``
    rising on both sides of its switch). Only a way against the chain is used, to refuse: no kind
    is recorded from it, so a pole or a negative value claims nothing here."""
    if (way := _shown_safely(rate, "c", prefix, domain)) is None:
        seen = sampled(rate, "c", domain) - {0}
        way = seen.pop() if len(seen) == 1 else None
    return way


def against(reading: dict) -> str:
    """The refusal of a reading of :func:`refuse_against_chain` moving against its chain."""
    agent, rate = reading["agent"], rate_of(reading)
    if reading.get("way") == 0:
        return (f"binding {reading['binding']!r}: {reading['says']}, but neither the chain's net "
                f"rate nor any row's own changes as {agent} rises: its step drives nothing. Write "
                "the step to drive it")
    return (
        f"binding {reading['binding']!r}: {reading['says']}, but {rate} "
        f"{'falls' if reading['want'] > 0 else 'rises'} as {agent} rises"
        + (", beside what mass action does" if reading["taken"] else "")
        + ": write it to move the way the chain says"
    )


def rate_of(reading: dict) -> str:
    """What a reading of :func:`refuse_against_chain` reads, in words."""
    if row := reading.get("row"):
        lowers = reading.get("drives", 1) < 0  # a row driving the chain's last reaction down
        return f"the net rate of row {row!r}" + (
            f", which lowers the reaction of row {reading['binding'].split(JOIN)[-1]!r},"
            if lowers else "")
    return f"the rate of rule {reading['rule']!r}" if reading["rule"] else "the chain's net rate"


def _as_written(signed, positions, unsigned, prefix: str) -> dict[str, int | None]:
    """How each regulator at ``positions`` moves the rates :func:`_written` gives that read it,
    each in ``signed`` with the ranges :func:`sampled` reads it over: the one way every one is
    shown to move (:func:`shown`); ``None`` where one is not, can go negative or pass a pole
    (:func:`_well_posed`), two disagree, or it is ``unsigned``; ``0`` where none reads it."""
    deadline = monotonic() + ROW_SECONDS
    posed = [_well_posed(rate.value) for rate, _ in signed]
    out = {}
    for s in positions:
        ways = {_shown_safely(rate, s, prefix, domain) if ok and monotonic() < deadline else None
                for (rate, domain), ok in zip(signed, posed) if s in rate.regulators}
        out[s] = None if s in unsigned or len(ways) > 1 else ways.pop() if ways else 0
    return out


def _reaction_of(stmt, emission, stmts: dict, chain: bool = False):
    """What the row's net rate is the rate of: the reaction its chain composes into
    (:attr:`mechanisms.Emission.reaction`), else its statement as the chain builds it, without
    the states its folded rows make (:func:`mechanisms._as_read`; ``stmts`` by prefix). With
    ``chain``, a joint scheme's whole chain: each form a written step makes for it taken as that
    step takes it, so the net rate holds only what the chain takes from outside and solves what
    its steps make at their steady state (BCAT{pS33}, which GSK3 makes for its degradation)."""
    from .mechanisms import _as_read, _changed, _compatible, _refuse_undone, _with_facets
    from .statements import Composed, taken_and_made

    if emission.reaction:
        return Composed.from_json(emission.reaction)
    reaction = _as_read(stmt, [stmts[p] for p in emission.folded])
    written = [stmts[p] for p in emission.joint[:-1] if p not in emission.folded]
    if not chain or not written:
        return reaction
    takes, makes = (list(x) for x in taken_and_made(reaction))
    through = reaction.real_agent_list()
    for step in reversed(written):
        taken, given = taken_and_made(step)
        for after in (a for a, e in given if e > 0):
            ats = [i for i, t in enumerate(takes)
                   if t.name == after.name and _compatible(t, after, set())]
            before = next((x for x in taken if x.name == after.name), None)
            for at in reversed(ats):  # each copy it makes (both partners of a homodimer)
                through.append(takes[at])  # what a step hands on is the chain's own, solved
                new = [_with_facets(takes[at], before, _changed(before, after))] if (
                    before is not None) else list(taken)
                # What the last steps take away, they now take away as the step took it.
                makes = [(m, e) for m, e in makes if not (e < 0 and m.name == after.name)] + [
                    (x, e) for m, e in makes if e < 0 and m.name == after.name for x in new]
                takes[at:at + 1] = new
    _refuse_undone(JOIN.join(emission.joint), takes, makes)
    return Composed(takes, makes, through)


def _direct(model, emission, stmts: dict, molecules: dict, steps: dict, prefix: str
            ) -> tuple[list[tuple[NetRate, int, str]], bool]:
    """Each written row's own net rate (:func:`net_rate`: a step's reaction or the last row's, on
    the rules that run no other written row's claim with that row's subject in them, its
    reactants held and its products absent, as a lone row's is), with the sign its claim drives
    the chain's last reaction with and its prefix: what an input does directly, read where its
    total effect on the chain is shown nil (E3 or a drug on it, after a step nothing undoes,
    which fixes the chain's flux). And whether every row's net rate was read."""
    from .constraints import _subject
    from .mechanisms import _chain_links, _signs

    if not steps:
        return [], True
    over = tuple(stmts[p] for p in emission.joint)
    sign = _signs(over, *_chain_links(over))
    rows = {row: _reaction_of(over[k], emission, stmts) for k, row in enumerate(emission.joint)
            if row not in emission.folded}
    claims = {row: (_claim(model, claim), _containing(model, [c]) if (
        c := _subject(stmts[row])) else None) for row, claim in rows.items()}

    def drives(rx: dict, species: set[int] | None) -> bool:
        """Whether the subject's ``species`` take part in ``rx`` or its rate reads them."""
        return species is None or bool(set(rx["reactants"]) & species) or (
            (read := _reading(model, rx, {"c": species}))[1]["c"] in read[0].free_symbols)

    runs: dict[str, set[str]] = {rule: set() for rule in emission.rules}
    for rx in (rx for rx in model.reactions if set(rx["rule"]) & set(emission.rules)):
        for rule in rx["rule"]:
            runs[rule] |= {row for row, (effects, subject) in claims.items()
                           if _runs(rx, effects) and drives(rx, subject)}
    out, complete = [], True
    for k, row in enumerate(emission.joint):
        way = 1 if k == len(over) - 1 else sign(k)
        if row in emission.folded or not way:
            continue
        own = [rule for rule in emission.rules if not runs[rule] or row in runs[rule]]
        mine = [s for s in steps if s == f"step_{k}"]  # another step's subject, only where read
        try:
            out.append((net_rate(model, own, rows[row], molecules, present=mine), way, row))
        except MechanismError:
            complete = False
        except Exception:  # noqa: BLE001 - a check that breaks claims nothing; never a crash
            logger.exception("row %r: reading row %r's net rate failed", prefix, row)
            complete = False
    return out, complete


def _direct_way(signed: list[tuple[tuple[NetRate, object], int]], s: str, prefix: str
                ) -> int | None:
    """How ``s`` moves the rows' own net rates (:func:`_direct`), each ``(rate, domain)`` with
    the sign its claim drives the chain with: the one way every one that moves shows, ``0`` where
    none moves, ``None`` where one is not shown (or can go negative, or passes a pole) or two
    disagree."""
    ways = set()
    for (rate, domain), way in signed:
        moves = _shown_safely(rate, s, prefix, domain) if _well_posed(rate.value) else None
        ways.add(moves * way if moves else moves)
    ways.discard(0)
    return ways.pop() if len(ways) == 1 else None if ways else 0


def _direct_found(model, direct, s: str, kept: dict, times, prefix: str, policy, stated: dict,
                  emission, stmt, reaction) -> int | None:
    """Regulator ``s`` signed by its direct effect (:func:`_direct_way`), the rates it reads kept
    in ``kept`` for :func:`resign`; refused where every row's net rate was read and none moves
    with it (:func:`_unseen`)."""
    rates, complete = direct()
    on = [(j, way) for j, way, _ in rates if s in j.regulators]
    way = _direct_way([(_timed(j, times), w) for j, w in on], s, prefix)
    if way == 0 and complete:
        raise MechanismError(_unseen(model, emission, stmt, reaction, policy, prefix, stated, s))
    if on:
        kept.setdefault("direct", {})[s] = [stored(j) | {"sign": w} for j, w in on]
    return way or None


def _signed(rate: NetRate | None, none: str | None, direct, s: str, agent, want: int,
            says: str, taken: bool, emission, readings: dict, times, prefix: str) -> None:
    """Sign a written step's subject, at ``s``, by its total effect on the chain's net ``rate``
    where that moves, else, shown nil, by its direct effect on each row's own (``direct``,
    :func:`_direct`), each reading kept for :func:`resign`. Refused where one moves against the
    chain's ``want``, or where every row's net rate was read and none moves: its step drives
    nothing, unless its step takes it, its mass action no sign. With no net rate (``none``, why)
    nothing is claimed, and the reading kept says so."""
    reading = {"want": want, "binding": JOIN.join(emission.joint), "says": says, "rule": None,
               "agent": agent.name, "taken": False}
    if rate is None:
        readings.setdefault(prefix, []).append(reading | {"way": None, "none": none})
        return

    def read(on: NetRate, way: int, row: str | None) -> dict:
        return reading | {"rate": stored(on), "want": want * way, "row": row, "drives": way,
                          "way": _coefficient(*_timed(on, times), prefix)}

    found = [read(replace(rate, regulators={"c": rate.regulators[s]}), 1, None)] if (
        rate.regulators.get(s)) else []
    if all(r["way"] == 0 for r in found):
        rates, complete = direct()
        found = [read(replace(j, regulators={"c": j.regulators[s]}), way, row)
                 for j, way, row in rates if j.regulators.get(s)]
        if complete and not taken and all(r["way"] == 0 for r in found):
            raise MechanismError(against(reading | {"way": 0}))
    for r in found:
        if r["way"] == -r["want"]:
            raise MechanismError(against(r))
    if kept := [r for r in found if r["way"] != 0]:  # an unshown one is warned of
        readings.setdefault(prefix, []).extend(kept)


def _steps(emission, stmts: dict) -> dict[str, tuple]:
    """For a joint scheme's row joined last, each written step's subject, by a position of its
    own: the agent, the sign the chain drives the last row's reaction with it, the words of a
    refusal (:func:`against`), and whether its own step takes it (an autophosphorylation)."""
    from .constraints import _subject
    from .mechanisms import _chain_links, _signs
    from .statements import _reactants

    if not emission.joint or emission.prefix != emission.joint[-1] or emission.reaction:
        return {}
    key = emission.joint
    over = tuple(stmts[p] for p in key)
    sign = _signs(over, *_chain_links(over))
    out = {}
    for k in range(len(key) - 1):
        if key[k] not in emission.folded and (c := _subject(over[k])) and (want := sign(k)):
            out[f"step_{k}"] = (c, want, f"by row {key[k]!r}, {c.name} "
                                         f"{'raises' if want > 0 else 'lowers'} the reaction of "
                                         f"row {key[-1]!r}",
                                c.name in {a.name for a in _reactants(over[k])})
    return out


def bound(emission, stated: dict) -> dict:
    """The regulators ``emission``'s rules bind as molecules of their own, by stated position, each
    the agent ``stated`` (kind to agents): what :func:`net_rate` holds at its free amount."""
    out = {}
    for name in emission.regulator_molecules:
        kind, _, i = position(name).rpartition("_")
        out[position(name)] = stated[kind][int(i)]
    return out


def _unupgraded(found: dict[str, int | None], consumes: dict) -> dict[str, int | None]:
    """``found``, a ``modulated_by`` that also acts on a step taking the product away left
    unsigned: J, its products absent, does not see that step, and at steady state the product can
    move the other way (sweep case33/gexpr5: obj falls from 1 to 0.68 as M rises, J rises)."""
    return {s: None if s in consumes and s.startswith("modulated_by") else way
            for s, way in found.items()}


def _consuming(model: pysb.Model, emission, stmt, stated: dict) -> dict[str, list[str]]:
    """For each regulator ``stated`` (kind to agents), by position, the steps of the row that read
    it (:func:`_reading`) or bind it and take a product away (a degradation of what a synthesis
    makes), each as ``before >> after``."""
    inputs = {f"{kind}_{i}": _containing(model, [agent], alone=True)
              for kind, agents in stated.items() for i, agent in enumerate(agents)}
    products = {i for i, effect in _claim(model, stmt).items() if effect > 0}
    out: dict[str, list[str]] = {}
    for rx in model.reactions:
        if not set(rx["rule"]) & set(emission.rules) or not any(
                rx["reactants"].count(i) > rx["products"].count(i) for i in products):
            continue
        value, amounts = _reading(model, rx, inputs)
        step = "`{} >> {}`".format(*map(_side, _sides(model, rx)))
        for s, x in amounts.items():
            if (x in value.free_symbols or set(rx["reactants"]) & inputs[s]) \
                    and step not in out.get(s, []):
                out.setdefault(s, []).append(step)
    return out


def _sides(model: pysb.Model, rx: dict) -> tuple:
    """The patterns reaction ``rx`` runs from and to: its rule's, the way it runs."""
    rule = model.rules[rx["rule"][0]]
    sides = (rule.reactant_pattern, rule.product_pattern)
    return sides[::-1] if rx["reverse"][0] else sides


def _binds(rule: pysb.Rule, agent) -> bool:
    """Whether ``rule`` names ``agent``'s molecule on either side."""
    return _n(agent.name) in {
        mp.monomer.name for pattern in (rule.reactant_pattern, rule.product_pattern)
        for cp in pattern.complex_patterns if cp is not None for mp in cp.monomer_patterns
    }


def _well_posed(value: sympy.Expr) -> bool:
    """Whether J is shown never negative and finite for every value of its names: below 0, or past
    a pole, its sign says nothing of which way the reaction runs (sweep multi108: J(M2=0.5) = -2,
    J(1.5) = +2). A sum not shown term by term is shown with each ``exp(v)`` in it, ``v`` never
    positive, read as ``1 - w`` for a ``w`` never negative: ``k*(1 - exp(-X/K))`` is ``k*w``."""
    from .mechanisms import SIGN_TERMS, _sign, _terms

    def never_negative(e) -> bool:
        if e.is_nonnegative or _sign(e) == 1:
            return True
        if isinstance(e, sympy.Add):
            return all(never_negative(a) for a in e.args) or below_one(e)
        if isinstance(e, sympy.Mul):
            return all(never_negative(a) for a in e.args)
        if isinstance(e, sympy.Piecewise):
            return all(never_negative(branch) for branch, _ in e.args)
        if isinstance(e, sympy.Pow):
            return bool(e.exp.is_even) or never_negative(e.base)
        return isinstance(e, sympy.exp)

    def below_one(e) -> bool:
        bound = {f: 1 - sympy.Dummy(nonnegative=True) for f in e.atoms(sympy.exp)
                 if _sign(f.args[0]) == -1}
        return bool(bound) and never_negative(e.xreplace(bound))

    def positive(e) -> bool:
        if e.is_positive:
            return True
        if isinstance(e, sympy.Add):
            return all(never_negative(a) for a in e.args) and any(positive(a) for a in e.args)
        if isinstance(e, sympy.Mul):
            return all(positive(a) for a in e.args)
        if isinstance(e, sympy.Pow):
            return positive(e.base) or bool(e.exp.is_even and e.base.is_nonzero)
        if isinstance(e, sympy.Piecewise):
            return all(positive(branch) for branch, _ in e.args)
        return isinstance(e, sympy.exp)

    def shown(form) -> bool:
        finite = all(positive(p.base) for p in form.atoms(sympy.Pow) if p.exp.is_negative) and all(
            positive(f.args[0]) for f in form.atoms(sympy.log))
        return finite and never_negative(form)

    # Over one denominator a pole that cancels goes: `k/(1/X + 1/K)` is `k*K*X/(K + X)`.
    return shown(value) or (_terms(value) <= SIGN_TERMS and shown(sympy.together(value)))


def times(problem) -> tuple[float, float] | None:
    """The times a problem's rates are read at: from the earliest start of an experiment's first
    simulated period (0 for a measurement in none) to its last finite measurement or period.
    ``None`` where it has no measurement."""
    import pandas as pd

    from .problem import EXPERIMENT_ID, TIME as AT, experiment_starts

    measured = getattr(problem, "measurement_df", None)
    if measured is None or AT not in measured.columns or not len(measured):
        return None
    starts = [start for start, _ in experiment_starts(problem).values() if np.isfinite(start)]
    ends = list(pd.to_numeric(measured[AT], errors="coerce"))
    periods = getattr(problem, "experiment_df", None)
    if periods is not None and AT in periods.columns and EXPERIMENT_ID in periods.columns:
        ends += list(pd.to_numeric(periods[AT], errors="coerce"))
    finite = [float(t) for t in [*starts, *ends] if np.isfinite(t)]
    low = min(starts or [0.0])
    return low, max([low, *finite])


def _timed(rate: NetRate, span) -> tuple[NetRate, dict[str, tuple[float, float]] | None]:
    """``rate`` read over ``span``, the times :func:`times` gives: ``time`` of either sign where
    an experiment starts before 0, and the range :func:`sampled` reads it over."""
    if span is None:
        return rate, None
    if span[0] < 0:
        either = {TIME: sympy.Symbol(TIME.name, real=True)}
        rate = replace(
            rate, value=rate.value.xreplace(either),
            over_steps=None if rate.over_steps is None else rate.over_steps.xreplace(either),
            steps={c: e.xreplace(either) for c, e in rate.steps.items()},
        )
    return rate, {TIME.name: span}


def _unsigned(positions) -> dict[str, str]:
    return {s: "modulated_by" for s in positions if not s.startswith("modulated_by")}


def _derived(found: dict[str, int | None]) -> dict[str, str]:
    """The kinds ``found`` (stated position to the way J moves, ``0`` read as not shown) records
    where they differ from the kinds stated."""
    kinds = {s: RECORDED[None if way == 0 else way] for s, way in found.items()}
    return {s: kind for s, kind in kinds.items() if s.rpartition("_")[0] != kind}


def _shown_safely(rate: NetRate, s: str, prefix: str, domain=None) -> int | None:
    try:
        return shown(rate, s, domain)
    except Exception:  # noqa: BLE001 - a sign that breaks is not shown; never a crash
        logger.exception("row %r: signing %s failed", prefix, s)
        return None


# ------------------------------------------------------------------------------- a version's bounds
def stored(rate: NetRate) -> dict:
    """``rate`` as a version's record keeps it: J as text over names of its own (``p0`` a
    parameter, ``a1`` an amount, ``t2`` a conserved total, ``time``), what each name is, the names
    each regulator reads, and J over its steps (``c0`` a step's coefficient) with each step's."""
    over = rate.over_steps.free_symbols - set(rate.steps) if rate.over_steps is not None else set()
    symbols = sorted(
        rate.value.free_symbols | {x for xs in rate.regulators.values() for x in xs} | over
        | {x for coefficient in rate.steps.values() for x in coefficient.free_symbols},
        key=str,
    )
    names, kinds = {}, {}
    for k, symbol in enumerate(symbols):
        if symbol == TIME:
            name, kinds["time"] = "time", {"time": True}
        elif symbol.name in rate.parameters:
            name = f"p{k}"
            kinds[name] = {"parameter": rate.parameters[symbol.name]} | (
                {} if symbol.is_positive else {"nonnegative": True})
        elif symbol.name.startswith("total"):
            name, kinds[f"t{k}"] = f"t{k}", {"total": symbol.name}
        else:
            name = f"a{k}"
            kinds[name] = {"amount": symbol.name, "nonnegative": not symbol.is_positive}
        names[symbol] = sympy.Symbol(name)
    steps = {c: sympy.Symbol(f"c{k}") for k, c in enumerate(sorted(rate.steps, key=str))}
    return {
        "J": str(rate.value.xreplace(names)),
        "names": kinds,
        "regulators": {s: [names[x].name for x in xs] for s, xs in rate.regulators.items()},
        **({
            "over_steps": str(rate.over_steps.xreplace(names).xreplace(steps)),
            "steps": {steps[c].name: str(e.xreplace(names)) for c, e in rate.steps.items()},
        } if rate.over_steps is not None else {}),
    }


def restored(data: dict) -> NetRate:
    """The net rate :func:`stored` kept, each name signed as it was built, every comparison as it
    was kept (read over signed names, ``p0 > 0`` was decided)."""
    from .mechanisms import over

    symbols = {}
    for name, kind in data["names"].items():
        sign = {"nonnegative": True} if kind.get("time") or kind.get("nonnegative") else {
            "positive": True}
        symbols[name] = sympy.Symbol(name, **sign)
    plain = {name: sympy.Symbol(name) for name in data["names"]}
    steps = {name: sympy.Symbol(name) for name in data.get("steps", {})}

    def read(text: str) -> sympy.Expr:
        return over(sympy.sympify(text, locals={**plain, **steps, "Piecewise": sympy.Piecewise}),
                    symbols)

    return NetRate(
        read(data["J"]),
        {s: tuple(symbols[n] for n in names) for s, names in data["regulators"].items()},
        read(data["over_steps"]) if "over_steps" in data else None,
        {steps[name]: read(text) for name, text in data.get("steps", {}).items()},
        {name: kind["parameter"] for name, kind in data["names"].items() if "parameter" in kind},
    )


def bounded(rate: NetRate, problem, keep: bool = False
            ) -> tuple[NetRate, dict[str, tuple[float, float]]]:
    """``rate`` with each parameter as ``problem`` holds it, and the range each name is sampled
    over: a fixed parameter at its value; an estimated one within its bounds, positive where its
    lower bound is or its scale is a log, negative where its upper bound is, of either sign where
    neither (:func:`_ranged`), or, with ``keep``, as it was built where they lie within the values
    it was signed over (:func:`_on_bounds`); a condition input over the values its conditions set and the
    model's own, which holds wherever no period sets it (a pre-equilibration with no condition, a
    measurement in no experiment); ``time`` over :func:`times`. A name ``problem`` does not hold
    keeps the sign it was built with."""
    import pandas as pd

    from .problem import (
        ESTIMATE, LOWER_BOUND, NOMINAL_VALUE, PARAMETER_ID, PARAMETER_SCALE, TARGET_ID,
        TARGET_VALUE, UPPER_BOUND,
    )

    table = problem.parameter_df
    if table is not None and PARAMETER_ID in table.columns:
        table = table.set_index(PARAMETER_ID)
    conditions = problem.condition_df
    inputs: dict[str, list] = {}
    if conditions is not None and TARGET_ID in conditions.columns:
        for target, value in zip(conditions[TARGET_ID], conditions[TARGET_VALUE]):
            inputs.setdefault(str(target), []).append(value)
    swap, domain = {}, {}
    for symbol in rate.value.free_symbols:
        pid = rate.parameters.get(symbol.name)
        if pid is None:
            continue
        # A condition input first: its periods set it whatever a parameter row of its id says
        # (PEtab forbids both, and reconcile keeps it out of the table, but nothing here relies
        # on that).
        if pid in inputs:
            default = _model_value(problem, pid)
            values = pd.to_numeric(pd.Series([*inputs[pid], default]), errors="coerce")
            if values.isna().any():
                swap[symbol] = sympy.Symbol(symbol.name, real=True)
                continue
            low, high = float(values.min()), float(values.max())
            if low == high:
                swap[symbol] = sympy.Float(low)
                continue
            swap[symbol] = _ranged(symbol.name, low, high, domain)
        elif table is not None and pid in table.index:
            row = table.loc[pid]
            if not bool(int(row.get(ESTIMATE, 1))):
                swap[symbol] = sympy.Float(float(row[NOMINAL_VALUE]))
                continue
            low, high = float(row[LOWER_BOUND]), float(row[UPPER_BOUND])
            if str(row.get(PARAMETER_SCALE, "lin")) in ("log", "log10"):
                low = max(low, 0.0)
            if keep and (low > 0 or (low == 0 and not symbol.is_positive)):
                domain[symbol.name] = (low, high if np.isfinite(high) else low + 1e6)
                continue
            swap[symbol] = _ranged(symbol.name, low, high, domain)
    if (span := times(problem)) is not None:
        if span[0] < 0:
            swap[TIME] = _ranged(TIME.name, span[0], span[1], domain)
        else:
            domain[TIME.name] = span
    return replace(
        rate,
        value=rate.value.xreplace(swap),
        steps={c: coefficient.xreplace(swap) for c, coefficient in rate.steps.items()},
    ), domain


def _on_bounds(rate: NetRate, problem, sign) -> int | None:
    """``sign(rate, domain)`` on ``problem``'s bounds: first with each name whose bounds lie within
    the values it was built over kept as built, since a direction shown for every such value holds
    within them (sympy loses a cascade's proof once each name is written out on its bounds); else
    each written out on its bounds (:func:`bounded`), where the proof needs them (`x - y`, x
    above y)."""
    way = sign(*bounded(rate, problem, keep=True))
    return way if way is not None else sign(*bounded(rate, problem))


def _model_value(problem, pid: str) -> float:
    """``pid``'s value in ``problem``'s model; NaN where it holds none, which leaves the input of
    either sign."""
    try:
        return float(problem.model.get_parameter_value(pid))
    except Exception:  # noqa: BLE001 - no model, or no such parameter: unknown
        return float("nan")


def _ranged(name: str, low: float, high: float, domain: dict) -> sympy.Expr:
    """A name ranging from ``low`` to ``high``, as what sympy can sign: both ends where both are
    finite, ``low + (high - low)*u/(1 + u)`` with ``u`` never negative (so `1 - e` over `e` in
    [0, 1] is never negative); else its lower bound plus a name never negative where that bound
    is not, its upper bound less one where that is not positive, and a real name of either sign
    otherwise; ``domain`` gets the range of the name it is written in."""
    if np.isfinite(low) and np.isfinite(high) and high > low:
        u = sympy.Symbol(f"{name}__within", nonnegative=True)
        domain[u.name] = (1e-6, 1e6)
        return low + (high - low) * u / (1 + u)
    span = min(high - low, 1e6) if np.isfinite(high - low) else 1e6
    if low >= 0:
        over = sympy.Symbol(f"{name}__over", nonnegative=True)
        domain[over.name] = (0.0, span)
        return low + over
    if high <= 0:
        under = sympy.Symbol(f"{name}__under", nonnegative=True)
        domain[under.name] = (0.0, span)
        return high - under
    domain[name] = (low, high)
    return sympy.Symbol(name, real=True)


def resign(record: dict, problem) -> tuple[dict, int, list[str]]:
    """``record`` (a version's statements record) with each row's regulators signed again on
    ``problem``'s parameter table, conditions and measurements (:func:`bounded`): the kinds a
    version records are its own bounds', so a bound or a scale an edit changes can change them.
    Never refuses: a regulator J is not shown to move with is ``modulated_by``; a row with no one
    net rate is signed on the written rates :func:`record` kept (:func:`_written`), and each
    reading :func:`refuse_against_chain` kept is signed again (its ``way``). A row built
    before its net rate was kept with it (provenance older than this) keeps the kinds it had:
    unsigned, not downgraded. Returns the record, the prefixes of the rows the check failed on
    (each logged, each claiming no direction, their count kept in the record as
    ``regulator_check_failures`` while there are any), and those of the rows left unsigned."""
    from copy import deepcopy

    from .statements import row_regulators

    record, failed, unsigned = deepcopy(record), [], []
    for row in record.get("rows", []):
        emission = row.get("emission") or {}
        for reading in (emission.get("rate") or {}).get("coefficients") or ():
            if "rate" not in reading:  # read on no net rate: nothing to sign
                continue
            try:
                reading["way"] = _on_bounds(restored(reading["rate"]), problem, lambda r, d: (
                    _coefficient(r, d, row.get("prefix"))))
            except Exception:  # noqa: BLE001 - a sign that breaks is not shown; never a crash
                logger.exception("row %r: signing a reading on the version's bounds failed",
                                 row.get("prefix"))
                reading["way"] = None
        stated = row_regulators(row)
        positions = [f"{kind}_{i}" for kind, agents in stated.items() for i in range(len(agents))]
        if not positions:
            continue
        data = emission.get("rate") or {}
        if not data:
            unsigned.append(row.get("prefix"))
            continue
        if data.get("failed"):
            emission["derived"] = _unsigned(positions)
            failed.append(row.get("prefix"))
            continue
        try:
            if "J" in data:
                rate = restored(data)
                ill = not _well_posed(bounded(rate, problem)[0].value)
                deadline = monotonic() + ROW_SECONDS
                found = {s: None if ill else _on_bounds(rate, problem, lambda r, d, s=s: shown(
                    r, s, d)) if monotonic() < deadline else None for s in positions}
            else:
                ill = False
                found = _as_written(
                    [bounded(restored(r), problem) for r in data.get("written", ())], positions,
                    set(data.get("unsigned", ())), row.get("prefix"))
            for s, rates in (data.get("direct") or {}).items():
                if found.get(s) == 0:
                    found[s] = _direct_way([(bounded(restored(r), problem), r["sign"])
                                            for r in rates], s, row.get("prefix")) or None
        except Exception:  # noqa: BLE001 - a sign that breaks is not shown; never a crash
            logger.exception("row %r: signing its regulators on the version's bounds failed",
                             row.get("prefix"))
            emission["derived"] = _unsigned(positions)
            failed.append(row.get("prefix"))
            continue
        emission["derived"] = _derived(_unupgraded(found, data.get("consumes") or {}))
        if ill:
            data["ill_posed"] = True
        else:
            data.pop("ill_posed", None)
    if failed:
        record["regulator_check_failures"] = len(failed)
    else:
        record.pop("regulator_check_failures", None)
    return record, failed, unsigned


def _unseen(model, emission, stmt, reaction, policy, prefix, stated, s: str) -> str:
    """The refusal of a regulator J does not change with: the steps that read it, and, where one
    step does and a statement makes it alone (a degradation, a dissociation, a way back), that
    step's row."""
    from .mechanisms import _direction

    kind_, i = s.rpartition("_")[0], int(s.rpartition("_")[2])
    species = _containing(model, [stated[kind_][i]], alone=True)
    steps = {}  # each step of the row reading it, as it runs: its sides, and the way its rate moves
    for rx in (rx for rx in model.reactions if set(rx["rule"]) & set(emission.rules)):
        value, amounts = _reading(model, rx, {s: species})
        if amounts[s] in value.free_symbols:
            ways = steps.setdefault((rx["rule"][0], rx["reverse"][0]), (_sides(model, rx), set()))
            ways[1].add(_direction(value, amounts[s]))
    steps = [(*sides, ways.pop() if len(ways) == 1 else None) for sides, ways in steps.values()]
    agent = _agent(stated, s)
    rewrite = f"Or rewrite the rows folded into its rate ({', '.join(emission.folded)})"
    molecule = bound(emission, stated).get(s)
    if molecule is not None and not steps:
        binding = " and ".join(
            f"`{_side(rule.reactant_pattern)} {'|' if rule.is_reversible else '>>'} "
            f"{_side(rule.product_pattern)}`"
            for rule in (model.rules[name] for name in emission.rules) if _binds(rule, molecule)
        )
        return (
            f"row {prefix!r}: {policy!r} binds `{_said(s, stated)}` in {binding}, and the net rate "
            "of its reaction, its products absent, does not change with it. Bound, an input changes "
            "that rate where a form it binds reacts otherwise than the free one, as where a step "
            "takes only the free enzyme; bound to a reactant it does not, since that rate holds the "
            f"free reactant at its amount. {rewrite}"
        )
    shown_steps = " and ".join(f"`{_side(before)} >> {_side(after)}`" for before, after, _ in steps)
    if _product_needed(model, emission, reaction, species):
        return (
            f"row {prefix!r}: {policy!r} reads `{_said(s, stated)}` only in {shown_steps}, where "
            "what it does needs the product present, and the net rate of its reaction holds its "
            "products at 0 (absent), so that rate does not change with it. Put that step on a row "
            f"of its own. {rewrite}"
        )
    advice = ""
    if len(steps) == 1:
        before, after, moves = steps[0]
        if (found := _step_row(stmt, before, after, moves, stated[kind_][i])) is not None:
            what, row, on = found
            shown_steps += f", {what}"
            advice = f"That step is a row of its own, `{row}`" + (
                f": join a row of {agent} acting on {on} to it instead. " if on else ". ")
    return (
        f"row {prefix!r}: {policy!r} reads `{_said(s, stated)}` only in {shown_steps}, and the net "
        "rate of its reaction, its products absent, does not change with it: a chain's input is "
        f"about the reaction of its last row. {advice}{rewrite}"
    )


def _product_needed(model, emission, stmt, species) -> bool:
    """Whether each step of the row whose rate reads the regulator of ``species`` (:func:`_reading`)
    needs a product of ``stmt`` present, all alike: reading its amount, or taking it as a reactant
    and giving it back with more (autocatalysis). Not where one such step does neither, or takes a
    product away (a way back, a degradation: the C cases)."""
    from .statements import _products

    products = {i for i, effect in _claim(model, stmt).items() if effect > 0}
    holding = _containing(model, [agent for agent, effect in _products(stmt) if effect > 0])
    how = set()
    for rx in (rx for rx in model.reactions if set(rx["rule"]) & set(emission.rules)):
        value, amounts = _reading(model, rx, {"input": species} | {f"{i}": {i} for i in holding})
        if amounts["input"] not in value.free_symbols:
            continue
        if any(rx["reactants"].count(i) > rx["products"].count(i) for i in products):
            return False
        if set(rx["reactants"]) & products:
            how.add("reactant")
        elif any(amounts[f"{i}"] in value.free_symbols for i in holding):
            how.add("amount")
        else:
            return False
    return len(how) == 1


def _step_row(stmt, before, after, moves: int | None, regulator) -> tuple[str, str, str] | None:
    """A step of row ``stmt``'s rules as a row of its own: what the step is, the row's statement in
    the notation, and the agent a row of ``regulator`` joined to it acts on, ``""`` where the row
    names ``regulator`` itself (its subject); ``None`` for a step no statement makes alone.
    ``moves`` is the way the step's own rate moves with ``regulator``."""
    from indra.assemblers.pysb.sites import get_mod_site_name

    from .notation import agent_text, statement_text

    def agent(mp):
        return next((a for a in named_agents(stmt) if _n(a.name) == mp.monomer.name), None)

    def text(statement) -> str | None:
        try:
            return statement_text(statement.to_json())
        except ValueError:  # what the notation cannot write
            return None

    left = [cp.monomer_patterns for cp in before.complex_patterns if cp is not None]
    right = [cp.monomer_patterns for cp in after.complex_patterns if cp is not None]
    if len(left) == 1 and len(left[0]) == 1 and not right and agent(left[0][0]) is not None:
        gone = agent(left[0][0])
        row = text(DecreaseAmount(None, gone))
        return row and (f"{agent_text(gone.to_json())}'s degradation", row, gone.name)
    if not left and len(right) == 1 and len(right[0]) == 1 and agent(right[0][0]) is not None:
        # A synthesis takes nothing a row could act on: what speeds it is its subject, and nothing
        # states what slows it.
        if moves == -1:
            return None
        made = agent(right[0][0])
        row = text(IncreaseAmount(regulator, made))
        return row and (f"{agent_text(made.to_json())}'s synthesis", row, "")
    if (len(left) == 1 and len(left[0]) == 2 and len(right) == 2 and all(len(c) == 1 for c in right)
            and sorted(m.monomer.name for m in left[0]) == sorted(c[0].monomer.name for c in right)
            and None not in (agent(m) for m in left[0])):
        first, second = (agent(m) for m in left[0])
        bound = deepcopy(first)
        bound.bound_conditions = [*bound.bound_conditions, BoundCondition(second)]
        row = text(Conversion(None, [bound], [first, second]))
        return row and ("the dissociation", row, first.name)
    if not (len(left) == len(right) == 1 and len(left[0]) == len(right[0]) == 1
            and left[0][0].monomer is right[0][0].monomer):
        return None
    was, now = left[0][0].site_conditions, right[0][0].site_conditions
    changed = {site for site in set(was) | set(now) if was.get(site) != now.get(site)}
    molecule = agent(left[0][0])
    if isinstance(stmt, Modification) and stmt.sub is not None and molecule is stmt.sub:
        if changed == {get_mod_site_name(stmt._get_mod_condition())}:
            inverse = modclass_to_inverse[type(stmt)]
            row = text(inverse(None, stmt.sub, stmt.residue, stmt.position))
            return row and ("the way back of its modification", row, stmt.sub.name)
    if (isinstance(stmt, RegulateActivity) and molecule is stmt.obj
            and changed == {stmt.obj_activity} and moves == 1):
        back = Inhibition if stmt.is_activation else Activation
        row = text(back(regulator, stmt.obj, stmt.obj_activity))
        return row and ("the way back of its activity", row, "")
    return None


def _side(pattern) -> str:
    return " + ".join(
        " % ".join(mp.monomer.name for mp in cp.monomer_patterns)
        for cp in pattern.complex_patterns if cp is not None
    ) or "None"


def _agent(stated: dict, s: str) -> str:
    from .notation import agent_text

    kind, _, i = s.rpartition("_")
    agent = stated[kind][int(i)]
    try:
        return agent_text(agent.to_json())
    except ValueError:
        return agent.name


def _said(s: str, stated: dict) -> str:
    return f"{REGULATORS[s.rpartition('_')[0]]} {_agent(stated, s)}"


def _short(expr: sympy.Expr, width: int = 240) -> str:
    text = str(expr)
    return text if len(text) <= width else text[: width - 3] + "..."
