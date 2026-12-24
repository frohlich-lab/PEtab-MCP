"""Whether a chain's rate moves with each regulator it implies, as the chain's signs claim.

A regulator a chain implies ("sorafenib inhibits RAF" folded into "RAF phosphorylates MEK":
inhibited by sorafenib, :attr:`mechanisms.Emission.implied`) is a claim about the reaction of its
last row: which way the rate at which it makes its products moves as the regulator rises. That rate
is the row's net rate J (:func:`net_rate`), read off its binding's own rules as the model writes
them, expanded alone (:func:`binding_model`): the species the binding forms from one molecule of
each pattern its rules take and each amount its rates read, none another row makes. So it is the
rate of the binding as built: its own agents, its bindings, and every species a regulator's pattern
reads, however the mechanism spells it. Two names for one agent, an agent that is also a role:
each reads the same species, so each is one amount in J.

J is the reaction's initial rate, the way an enzymologist measures inhibition: its products absent.
A joint binding builds one irreversible rule, so J is that rule's rate times what each turn of it
makes of the product, or takes of a removed reactant. Which species are which is the statement's
to say (:data:`statements._REACTIONS`), not the rule's: a product is what the statement makes, or
what the reactions make and none uses, held at 0; every other species is held at its own amount, a
regulator's read by its pattern as an amount of its own, a product's too, and a reactant a row
makes a regulator too apart from the reactant held (:func:`_taken`).

A direction counts as shown where sympy proves it (:func:`mechanisms._direction`) and J, read at
:data:`SAMPLES` points across its names' ranges, moves no other way (:func:`sampled`); a refusal
rests only on what is shown so.
"""

from __future__ import annotations

import logging
import re
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import count
from time import monotonic

import numpy as np
import pysb
import sympy
from indra.assemblers.pysb.assembler import _n
from indra.statements import Agent
from pysb.core import time
from sympy.core.relational import Relational

from .errors import MechanismError
from .statements import JOIN, REGULATOR_NAME, REGULATORS

logger = logging.getLogger(__name__)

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
    #: Each name in J that is a parameter, and its id: what a version's table signs it by.
    parameters: dict[str, str] = field(default_factory=dict)


def position(name: str) -> str:
    """The stated position a regulator name stands for: ``inhibited_by``, the one of its kind, is
    ``inhibited_by_0``."""
    return name if name[-1].isdigit() else f"{name}_0"


def net_rate(model: pysb.Model, rules, stmt,
             taken: dict[str, tuple[set[int], set[int]]] | None = None) -> NetRate:
    """The net rate J of the row whose ``rules`` built ``stmt``, on ``model`` expanded (see the
    module docstring). ``taken``, by a key, the species of each input the reaction takes, free and
    in any complex, what a rate reads of them but its products an amount of its own, ``[key]``,
    apart from what mass action takes. Raises :class:`MechanismError` saying why there is none: no
    reaction, one it shares with another row, or a rate not finite with its products absent."""
    from .mechanisms import _vanishes, over
    from .statements import _products

    rules = set(rules)
    reactions = [rx for rx in model.reactions if set(rx["rule"]) & rules]
    if not reactions:
        raise MechanismError("its rules make no reaction in the model")
    if any(set(rx["rule"]) - rules for rx in reactions):
        raise MechanismError("BioNetGen merged one of its reactions with another row's")
    read: dict[str, set[pysb.Observable]] = {}
    for rule in (model.rules[name] for name in rules):
        for obs in _observables(rule.rate_forward) | _observables(rule.rate_reverse):
            if found := _READ.search(obs.name):
                read.setdefault(position(found.group(1)), set()).add(obs)
    made = {i for rx in reactions for i in rx["products"]}
    used = {i for rx in reactions for i in rx["reactants"]}
    observed = {i for rate in _all_observables(model, rules) for i in rate.species}
    agents = {_n(agent.name) for agent in stmt.real_agent_list()}
    products = _containing(model, [a for a, e in _products(stmt) if e > 0], alone=True) | {
        i for i in made - used
        if {mp.monomer.name for mp in model.species[i].monomer_patterns} & agents}
    regulators = {i for observables in read.values() for o in observables for i in o.species}

    def held(i: int) -> sympy.Symbol:
        sign = {"nonnegative": True} if i in regulators else {"positive": True}
        return sympy.Symbol(f"[{model.species[i]}]", **sign)

    amounts = {i: sympy.Integer(0) if i in products else held(i) for i in made | used | observed}
    inputs = {key: (sympy.Symbol(f"[{key}]", positive=True), free - products, found)
              for key, (free, found) in (taken or {}).items()}

    def input_read(o: pysb.Observable) -> sympy.Expr | None:
        """The input the reaction takes whose molecules ``o`` counts, free among them (S, bound to
        the enzyme or not), products aside: one amount, whatever its forms, beside each other form
        it counts (S{uS5} of all S, the input S{pS5}). Of two, the one it counts more of, else the
        narrower (S{pS5} beside S)."""
        counted = set(o.species)
        symbol, found = max(((len(found & counted), -len(found), symbol, found)
                             for symbol, free, found in inputs.values() if free & counted),
                            key=lambda at: at[:2], default=(None, None))[-2:]
        return symbol and symbol + sympy.Add(*(
            c * amounts.get(i, 0) for i, c in zip(o.species, o.coefficients) if i not in found))

    stated = {o for observables in read.values() for o in observables}
    written = [_inlined(rx["rate"]) for rx in reactions]
    names = _named(model.parameters, written)
    change = dict.fromkeys(made | used, sympy.Integer(0))
    seen = {x for rate in written for o in rate.atoms(pysb.Observable)
            for x in getattr(input_read(o), "free_symbols", ())}
    for rx, rate in zip(reactions, written):
        rate = over(rate, {
            o.name: input_read(o) or sympy.Add(*(
                c * (held(i) if o in stated else amounts[i])
                for i, c in zip(o.species, o.coefficients)))
            for o in rate.atoms(pysb.Observable)
        } | {f"__s{i}": amount for i, amount in amounts.items()} | names | {time.name: TIME})
        for i in change:
            change[i] += (rx["products"].count(i) - rx["reactants"].count(i)) * rate
    regulated = {s: tuple({x for o in observables if (x := input_read(o)) is not None}) or tuple(
        held(i) for i in sorted({i for o in observables for i in o.species}))
        for s, observables in read.items()} | {
            key: (symbol,) if symbol in seen else () for key, (symbol, *_) in inputs.items()}
    # A stated agent is every form of it the row makes or takes, alone or in a complex (ERK
    # phosphorylated at T185, Y187 either way, bound to DUSP or not): one lump, its net rate the
    # sum over its forms.
    lumps = [(way, _containing(model, [a for a, e in _products(stmt) if e == way]))
             for way in (1, -1)] + [(1, products)]
    for way, lump in lumps:
        if any(not _vanishes(change[i]) for i in lump & set(change)):
            j = way * sympy.Add(*(change[i] for i in sorted(lump & set(change))))
            if j.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
                raise MechanismError("its net rate is not finite with its products absent")
            return NetRate(j, regulated, {p.name: p.name for p in model.parameters})
    return NetRate(sympy.Integer(0), regulated)  # each takes its product, or reads its amount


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


def direction(rate: NetRate, stated: str) -> int | None:
    """How J moves as the regulator at ``stated`` rises, as :func:`mechanisms._direction` shows it
    for each amount its pattern reads: ``0`` where it reads none J changes with, else the one way
    every one moves it; ``None`` where one cannot be shown or two disagree."""
    from .mechanisms import _direction

    moves = {_direction(rate.value, symbol) for symbol in rate.regulators.get(stated, ())} - {0}
    if None in moves or len(moves) > 1:
        return None
    return moves.pop() if moves else 0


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
    """Each binding's emission, its last row's, with its net rate J (``rate``, :func:`stored`), what
    J shows of each regulator its chain implies (:attr:`mechanisms.Emission.implied`; ``derived``,
    :func:`_signed`) and of each input its reaction takes (``rate``'s ``coefficients``,
    :func:`_taken`), for :func:`resign` to sign again on a version's bounds. Each name ranges as
    its assumptions allow here: a parameter is positive, or never negative where a comparison reads
    it (:func:`_named`).

    Refused only on what is shown: a regulator J does not change with (:func:`_unseen`); one nothing
    in the model forms is refused before (:func:`problem_sbml.to_antimony`). Where a row has no one
    net rate, nothing is claimed, the reason kept. ``rows`` are :func:`mechanisms.assemble`'s,
    ``model`` the rows' rules as written, each binding's read on a model of its own
    (:func:`binding_model`), ``time`` over ``times`` (:func:`times`)."""
    stmts, out = {row[2]: row[0] for row in rows}, []
    for (stmt, policy, prefix, *_), emission in zip(rows, emissions):
        if not emission.joint or prefix != emission.joint[-1]:
            out.append(emission)
            continue
        own = binding_model(model, emission.rules)
        taken = _taken(own, emission)
        positions = [f"{kind}_{i}" for kind, on in emission.implied.items() for i in range(len(on))]
        if not (taken or positions):
            out.append(emission)
            continue
        try:
            rate = net_rate(own, emission.rules, _reaction_of(stmt, emission, stmts),
                            {key: at for key, _, at in taken})
            data = stored(rate)
        except MechanismError as exc:
            data = {"none": str(exc)}
        except Exception:  # noqa: BLE001 - a check that breaks claims nothing; never a crash
            logger.exception("row %r: reading its net rate failed", prefix)
            data = {"none": "its net rate could not be read", "failed": True}
        if claims := [says | {"by": key} for key, says, _ in taken if says["want"]]:
            data["coefficients"] = claims
        data, derived, ways = _signed(data, positions, prefix, span=times)
        if unseen := next((s for s in positions if ways.get(s) == 0), None):
            stated = {k: [Agent._from_json(a) for a in on] for k, on in emission.implied.items()}
            raise MechanismError(_unseen(rate, emission, policy, prefix, stated, unseen))
        for says in data.get("coefficients", ()):
            if says["way"] == 0 and rate.regulators[says["by"]]:  # read, and J the same
                raise MechanismError(
                    f"binding {says['binding']!r}: {says['says']}, but the net rate of that "
                    "reaction, its products absent, does not change with it: read it in a step the "
                    "reaction runs through, or bind the row apart")
        out.append(replace(emission, derived=derived, rate=data))
    return out


def _taken(own: pysb.Model, emission) -> list[tuple[str, dict, tuple[set[int], set[int]]]]:
    """The drivers of a binding's reaction that it takes too, on the binding's ``own`` model: a name
    for each, what its rows say of it, and its species, free and in any complex. Mass action moves
    the rate with it whatever its rows say, so only what the rate reads beside is theirs to sign."""
    from .mechanisms import _agent_said

    out, binding = [], JOIN.join(emission.joint)
    rules = [rx for rx in own.reactions if set(rx["rule"]) & set(emission.rules)]
    for driver in emission.drivers:
        agent, want = Agent._from_json(driver["agent"]), driver["sign"]
        holding = _containing(own, [agent])
        if any(rx["reactants"].count(i) > rx["products"].count(i) for rx in rules for i in holding):
            said = _agent_said(agent)
            out.append((f"c{len(out)}", {
                "want": want, "binding": binding, "agent": said,
                "says": f"by row {', '.join(map(repr, driver['rows']))}, {said} "
                        f"{'raises' if want == 1 else 'lowers'} the reaction of row "
                        f"{emission.prefix!r}"}, (_containing(own, [agent], alone=True), holding)))
    return out


def copied(model: pysb.Model) -> pysb.Model:
    """A copy of ``model``, ``time`` itself (BioNetGen's export knows it by identity, and sympy's
    cache, once full, copies it), each expression over the copy's components as written: the copy
    builds each again, evaluated, over parameters sympy takes as positive from their seeded values,
    so a gate's `ko > 0` became True."""
    from .mechanisms import over

    out = deepcopy(model, {id(time): time})
    components = {c.name: c for c in out.components if isinstance(c, sympy.Symbol)}
    for expression in out.expressions:
        expression.expr = over(model.expressions[expression.name].expr, components)
    return out


def binding_model(model: pysb.Model, rules) -> pysb.Model:
    """``model``'s ``rules`` alone, expanded from one molecule of each pattern they take and of
    each amount their rates read (:func:`_concrete`): the species the binding forms itself, no
    form another row makes (K bound to X by a row `X binds K` beside it)."""
    from .overlap import partners
    from .problem_sbml import _expand

    source = copied(model)
    bonds = partners(source)
    own = pysb.Model(_export=False)
    for component in source.components:
        if not isinstance(component, pysb.Rule) or component.name in rules:
            own.add_component(component)
    own.reset_equations()  # the observables' species, were ``model`` expanded
    seeded: list[pysb.ComplexPattern] = []
    for cp in [*(cp for rule in own.rules for cp in rule.reactant_pattern.complex_patterns),
               *(cp for o in _all_observables(own, rules)
                 for cp in o.reaction_pattern.complex_patterns)]:
        if cp is None or (species := _concrete(own, cp, bonds)) is None or any(
                species.is_equivalent_to(x) for x in seeded):
            continue
        seeded.append(species)
        name = next(n for k in count(len(seeded)) if (n := f"seed_{k}") not in own.components.keys())
        own.add_component(amount := pysb.Parameter(name, 1.0, _export=False))
        own.add_initial(pysb.Initial(species, amount, _export=False))
    _expand(own)
    return own


def _concrete(model: pysb.Model, cp: pysb.ComplexPattern, bonds: dict
              ) -> pysb.ComplexPattern | None:
    """``cp`` as one species: each site as written, every other as it starts
    (:func:`mechanisms.default_state`), a bond to any partner joined to a molecule of ``cp`` the
    rules bond that site to (``bonds``, :func:`overlap.partners`), or, ``cp`` one molecule, to a
    new one as it starts, the one partner they bond it to (``EGFR{!EGFR}``, a dimer). ``None``
    where that is no one species."""
    from .mechanisms import default_state
    from .overlap import _split

    def bind(state: dict, site: str, bond: int) -> None:
        state[site] = bond if (written := _split(state.get(site))[0]) is None else (written, bond)

    mps = list(cp.monomer_patterns)
    states = [default_state(mp.monomer) for mp in mps]
    loose, numbers = [], count(100)
    for i, mp in enumerate(mps):
        for site, value in mp.site_conditions.items():
            state, bond = _split(value)
            if isinstance(state, str):
                states[i][site] = state
            if isinstance(bond, int):
                bind(states[i], site, bond)
            elif bond is pysb.ANY:
                loose.append((i, site))
    for i, site in loose:
        ends = bonds.get((mps[i].monomer.name, site), set())
        j, theirs = next(((j, s) for j, mp in enumerate(mps) for name, s in ends
                          if j != i and mp.monomer.name == name
                          and _split(states[j].get(s))[1] is None), (None, None))
        if j is None:
            if len(ends) != 1 or len(cp.monomer_patterns) > 1:
                return None
            (name, theirs), = ends
            mps.append(pysb.MonomerPattern(model.monomers[name], {}, None))
            states.append(default_state(model.monomers[name]))
            j = len(mps) - 1
        bind(states[i], site, bond := next(numbers))
        bind(states[j], theirs, bond)
    species = pysb.ComplexPattern([mp.monomer(**state) for mp, state in zip(mps, states)],
                                  cp.compartment)
    return species if species.is_concrete() else None


def against(reading: dict) -> str:
    """The refusal of an input the reaction takes (:func:`_taken`) moving against its chain."""
    return (
        f"binding {reading['binding']!r}: {reading['says']}, but its net rate "
        f"{'falls' if reading['want'] > 0 else 'rises'} as {reading['agent']} rises"
        ", beside what mass action does: write it to move the way the chain says"
    )


def _reaction_of(stmt, emission, stmts: dict):
    """What the row's net rate is the rate of: the reaction its chain composes into
    (:attr:`mechanisms.Emission.reaction`), else its statement as the chain builds it, without
    the states its folded rows but ways back make (:func:`mechanisms._as_read`; ``stmts`` by
    prefix)."""
    from .influence import ways_back
    from .mechanisms import _as_read
    from .statements import Composed

    if emission.reaction:
        return Composed.from_json(emission.reaction)
    back = ways_back(tuple(stmts[p] for p in emission.joint)) if emission.joint else {}
    return _as_read(stmt, [stmts[p] for p in emission.folded
                           if emission.joint.index(p) not in back])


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


def _signed(data: dict, positions: list[str], prefix: str, problem=None, span=None
            ) -> tuple[dict, dict[str, str], dict[str, int | None]]:
    """``data``, a net rate :func:`record` keeps, signed on ``problem``'s bounds (:func:`bounded`),
    or with none as its names' assumptions allow, ``time`` over ``span``: the ``way`` of each of
    its ``coefficients``; the kind each of ``positions`` is recorded as (:data:`RECORDED`), where it
    is not the one implied; and each way. A rate that can go negative or pass a pole
    (:func:`_well_posed`) shows none."""
    data = {k: v for k, v in data.items() if k != "ill_posed"}
    ways: dict[str, int | None] = {}
    if "J" in data:
        try:
            rate = restored(data)
            # As built first: a direction shown for every value holds within the bounds, and sympy
            # loses a cascade's proof once each name is written out on them.
            on = [bounded(rate, problem, span, keep=True), bounded(rate, problem, span)]
            if not any(_well_posed(r.value) for r, _ in on):
                data["ill_posed"] = True
            deadline = monotonic() + ROW_SECONDS
            for s in rate.regulators if "ill_posed" not in data else ():
                ways[s] = next((way for r, domain in on if monotonic() < deadline
                                and (way := shown(r, s, domain)) is not None), None)
        except Exception:  # noqa: BLE001 - a sign that breaks is not shown; never a crash
            logger.exception("row %r: signing its regulators failed", prefix)
            data, ways = data | {"failed": True}, {}
    if "coefficients" in data:
        data["coefficients"] = [c | {"way": ways.get(c["by"])} for c in data["coefficients"]]
    kinds = {s: RECORDED[ways.get(s) or None] for s in positions}
    return data, {s: kind for s, kind in kinds.items() if s.rpartition("_")[0] != kind}, ways


# ------------------------------------------------------------------------------- a version's bounds
def stored(rate: NetRate) -> dict:
    """``rate`` as a version's record keeps it: J as text over names of its own (``p0`` a
    parameter, ``a1`` an amount, ``time``), what each name is, and the names each regulator
    reads."""
    symbols = sorted(rate.value.free_symbols | {x for xs in rate.regulators.values() for x in xs},
                     key=str)
    names, kinds = {}, {}
    for k, symbol in enumerate(symbols):
        if symbol == TIME:
            name, kinds["time"] = "time", {"time": True}
        elif symbol.name in rate.parameters:
            name = f"p{k}"
            kinds[name] = {"parameter": rate.parameters[symbol.name]} | (
                {} if symbol.is_positive else {"nonnegative": True})
        else:
            name = f"a{k}"
            kinds[name] = {"amount": symbol.name, "nonnegative": not symbol.is_positive}
        names[symbol] = sympy.Symbol(name)
    return {
        "J": str(rate.value.xreplace(names)),
        "names": kinds,
        "regulators": {s: [names[x].name for x in xs] for s, xs in rate.regulators.items()},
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

    def read(text: str) -> sympy.Expr:
        return over(sympy.sympify(text, locals={**plain, "Piecewise": sympy.Piecewise}),
                    symbols)

    return NetRate(
        read(data["J"]),
        {s: tuple(symbols[n] for n in names) for s, names in data["regulators"].items()},
        {name: kind["parameter"] for name, kind in data["names"].items() if "parameter" in kind},
    )


def bounded(rate: NetRate, problem, span=None, keep: bool = False
            ) -> tuple[NetRate, dict[str, tuple[float, float]]]:
    """``rate`` with each parameter as ``problem`` holds it, and the range each name is sampled
    over: a fixed parameter at its value; an estimated one within its bounds, positive where its
    lower bound is or its scale is a log, negative where its upper bound is, of either sign where
    neither (:func:`_ranged`), or, with ``keep``, as it was built where they lie within the values
    it was signed over; a condition input over the values its conditions set and the model's own,
    which holds wherever no period sets it (a pre-equilibration with no condition, a measurement in
    no experiment); ``time`` over :func:`times`, or, with no ``problem``, ``span``. A name
    ``problem`` does not hold keeps the sign it was built with."""
    import pandas as pd

    from .problem import (
        ESTIMATE, LOWER_BOUND, NOMINAL_VALUE, PARAMETER_ID, PARAMETER_SCALE, TARGET_ID,
        TARGET_VALUE, UPPER_BOUND,
    )

    table = getattr(problem, "parameter_df", None)
    if table is not None and PARAMETER_ID in table.columns:
        table = table.set_index(PARAMETER_ID)
    conditions = getattr(problem, "condition_df", None)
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
    if (span := times(problem) if problem is not None else span) is not None:
        if span[0] < 0:
            swap[TIME] = _ranged(TIME.name, span[0], span[1], domain)
        else:
            domain[TIME.name] = span
    return replace(rate, value=rate.value.xreplace(swap)), domain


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
    ``problem``'s parameter table, conditions and measurements (:func:`_signed`): the kinds a
    version records are its own bounds', so a bound or a scale an edit changes can change them.
    Never refuses. A row built before its net rate was kept with it (provenance older than this)
    keeps the kinds it had: unsigned, not downgraded. Returns the record, the prefixes of the rows
    the check failed on (each logged, each claiming no direction, their count kept in the record as
    ``regulator_check_failures`` while there are any), and those of the rows left unsigned."""
    from .statements import row_regulators

    record, failed, unsigned = deepcopy(record), [], []
    for row in record.get("rows", []):
        emission, prefix = row.get("emission") or {}, row.get("prefix")
        positions = [f"{kind}_{i}" for kind, on in row_regulators(row).items()
                     for i in range(len(on))]
        if not (data := emission.get("rate") or {}):
            unsigned += [prefix] if positions else []
            continue
        built = {k: v for k, v in data.items() if k != "failed" or "J" not in data}
        emission["rate"], emission["derived"], _ = _signed(built, positions, prefix, problem)
        failed += [prefix] if emission["rate"].get("failed") else []
    if failed:
        record["regulator_check_failures"] = len(failed)
    else:
        record.pop("regulator_check_failures", None)
    return record, failed, unsigned


def _unseen(rate: NetRate, emission, policy, prefix, stated, s: str) -> str:
    """The refusal of a regulator J (``rate``) does not change with."""
    return (
        f"row {prefix!r}: {policy!r} reads `{_said(s, stated)}`, and the net rate of its reaction, "
        "its products absent, " + (
            "is 0: what it does needs the product present. Put that on a row of its own. "
            if rate.value == 0 else "does not change with it. ")
        + f"Or rewrite the rows folded into its rate ({', '.join(emission.folded)})"
    )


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
