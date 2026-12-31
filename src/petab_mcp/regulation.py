"""Whether a chain's rate moves with each regulator it implies, as the chain's signs claim.

A regulator a chain implies ("sorafenib inhibits RAF" folded into "RAF phosphorylates MEK":
inhibited by sorafenib, :attr:`mechanisms.Emission.implied`) is a claim about the reaction of its
scheme: which way the rate at which it makes its products moves as the regulator rises. That rate
is the binding's net rate J (:func:`net_rate`), read off its binding's own rules as the model writes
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
from collections.abc import Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import count, product
from time import monotonic

import numpy as np
import pysb
import sympy
from indra.assemblers.pysb.assembler import _n
from indra.statements import Agent
from pysb.core import time
from sympy.core.relational import Relational

from .errors import MechanismError
from .statements import REGULATOR_NAME, REGULATORS, Composed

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
             taken: dict[str, tuple[set[int], set[int], bool]] | None = None) -> NetRate:
    """The net rate J of the row whose ``rules`` built ``stmt``, on ``model`` expanded (see the
    module docstring). ``taken``, by a key, the species of each input the reaction takes, free and
    in any complex, what a rate reads of them but its products an amount of its own, ``[key]``,
    apart from what mass action takes, but where it is said to raise J, which mass action does too:
    there what is taken is a share of it. Raises :class:`MechanismError` saying why there is none:
    no reaction, one it shares with another row, or a rate not finite with its products absent."""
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
    products = (_containing(model, [a for a, e in _products(stmt) if e > 0], alone=True) | {
        i for i in made
        if {mp.monomer.name for mp in model.species[i].monomer_patterns} & agents}) - used
    regulators = {i for observables in read.values() for o in observables for i in o.species}

    def held(i: int) -> sympy.Symbol:
        sign = {"nonnegative": True} if i in regulators else {"positive": True}
        return sympy.Symbol(f"[{model.species[i]}]", **sign)

    amounts = {i: sympy.Integer(0) if i in products else held(i) for i in made | used | observed}
    #: What an input the reaction takes none of is: what a rate reads of it, a product too.
    beside = {key: found for key, (_, found, _) in (taken or {}).items() if not found & used}
    said = {i: held(i) for found in beside.values() for i in found}
    inputs = {key: (sympy.Symbol(f"[{key}]", positive=True), free - products, found)
              for key, (free, found, _) in (taken or {}).items()}
    raising = [inputs[key][:2] for key, (*_, raises) in (taken or {}).items() if raises]
    for i in used & set().union(*(free for _, free in raising)):
        amounts[i] = held(i) * sympy.Mul(*(symbol for symbol, free in raising if i in free))

    def input_read(o: pysb.Observable) -> tuple[sympy.Symbol, set[int]] | None:
        """The input whose molecules the reaction takes ``o`` counts, free among them (S, bound to
        the enzyme or not), products aside, and its species: one amount, whatever its forms. Of
        two, the one it counts more of, else the narrower (S{pS5} beside S)."""
        counted = set(o.species)
        return max(((len(found & counted), -len(found), symbol, found)
                    for symbol, free, found in inputs.values()
                    if free & counted and found & counted & used),
                   key=lambda at: at[:2], default=(None, None))[-2:]

    def amount(o: pysb.Observable) -> sympy.Expr:
        """What ``o`` counts: of the input it reads, that one amount, beside each other form
        (S{uS5} of all S, the input S{pS5})."""
        symbol, found = input_read(o)
        return (symbol or 0) + sympy.Add(*(
            c * (held(i) if o in stated and not symbol else said.get(i, amounts.get(i, 0)))
            for i, c in zip(o.species, o.coefficients) if not symbol or i not in found))

    stated = {o for observables in read.values() for o in observables}
    written = [_inlined(rx["rate"]) for rx in reactions]
    names = _named(model.parameters, written)
    change = dict.fromkeys(made | used, sympy.Integer(0))
    seen = {x for rate in written for o in rate.atoms(pysb.Observable)
            for x in amount(o).free_symbols} | {
                inputs[key][0] for key, (free, _, raises) in (taken or {}).items()
                if raises and free & used}
    for rx, rate in zip(reactions, written):
        rate = over(rate, {o.name: amount(o) for o in rate.atoms(pysb.Observable)} | {
            f"__s{i}": of for i, of in amounts.items()} | names | {time.name: TIME})
        for i in change:
            change[i] += (rx["products"].count(i) - rx["reactants"].count(i)) * rate

    def reads(observables, among=None) -> tuple[sympy.Symbol, ...]:
        """The amounts ``observables`` count, of the species ``among`` alone if given."""
        return tuple(sorted({symbol if symbol and i in found else held(i) for o in observables
                             for symbol, found in [input_read(o)] for i in o.species
                             if among is None or i in among}, key=str))

    regulated = {s: reads(observables) for s, observables in read.items()} | {
        key: reads(_all_observables(model, rules), beside[key]) if key in beside else (
            symbol,) if symbol in seen else () for key, (symbol, *_) in inputs.items()}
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


#: The kind of an input, by the way it drives the reaction: down, up, or neither shown.
RECORDED = {-1: "inhibited_by", 1: "activated_by", None: "modulated_by"}
WAY = {kind: way for way, kind in RECORDED.items()}


def decided(rows: int | None, rate: int | None) -> tuple[str, str | None]:
    """What is made of an input by the two things known of it, each found without the other: the
    way its ``rows`` drive the reaction (``None``: both ways, or, where the binding is
    :attr:`mechanisms.Emission.unfollowed`, not asked), and the way the net ``rate`` moves with it
    (``0``: proven not to; ``None``: neither way shown, for the reason the rate keeps). The kind it
    is recorded as, which is the rate's to say, and why it is refused, if it is: ``unread``, the
    rate not moving with it, or ``against``, moving the other way than its rows say."""
    return RECORDED[rate or None], "unread" if rate == 0 else (
        "against" if rate and rows == -rate else None)


def record(model: pysb.Model, built, emissions, times=None) -> list:
    """Each binding's emission with its net rate J (``rate``, :func:`stored`), what
    J shows of each regulator its chain implies (:attr:`mechanisms.Emission.implied`; ``derived``,
    :func:`_signed`) and of each input its reaction takes (``rate``'s ``coefficients``,
    :func:`_taken`), for :func:`resign` to sign again on a version's bounds. Each name ranges as
    its assumptions allow here: a parameter is positive, or never negative where a comparison reads
    it (:func:`_named`).

    Refused only on what is shown: a regulator J does not change with (:func:`_unseen`); one nothing
    in the model forms is refused before (:func:`problem_sbml.to_antimony`). Where a row has no one
    net rate, nothing is claimed, the reason kept. ``built`` are the :class:`mechanisms.Binding` of
    each, ``model`` the rows' rules as written, each binding's read on a model of its own
    (:func:`binding_model`), ``time`` over ``times`` (:func:`times`)."""
    out = []
    for b, emission in zip(built, emissions):
        own = binding_model(model, emission.rules, [
            Agent._from_json(x["agent"]) for x in emission.drivers]) if emission.joint else None
        taken = _taken(own, emission) if emission.joint else []
        positions = [f"{kind}_{i}" for kind, on in emission.implied.items() for i in range(len(on))]
        if not (taken or positions):
            out.append(emission)
            continue
        try:
            rate = net_rate(own, emission.rules, Composed.from_json(emission.reaction),
                            {key: at for key, _, at in taken})
            data = stored(rate)
        except MechanismError as exc:
            data = {"none": str(exc)}
        except Exception:  # noqa: BLE001 - a check that breaks claims nothing; never a crash
            logger.exception("binding %r: reading its net rate failed", b.key)
            data = {"none": "its net rate could not be read", "failed": True}
        if claims := [says | {"by": key} for key, says, _ in taken if says["want"]]:
            data["coefficients"] = claims
        data, derived, ways = _signed(data, positions, b.key, span=times)
        if unseen := next((s for s in positions if decided(None, ways.get(s))[1]), None):
            stated = {k: [Agent._from_json(a) for a in on] for k, on in emission.implied.items()}
            raise MechanismError(_unseen(rate, emission, b.policy, stated, unseen))
        for says in data.get("coefficients", ()):
            if decided(None, says["way"])[1] and rate.regulators[says["by"]]:  # read, J the same
                raise MechanismError(
                    f"binding {says['binding']!r}: {says['says']}, but the net rate of that "
                    "reaction, its products absent, does not change with it: read it in a step the "
                    "reaction runs through, or bind the row apart")
        out.append(replace(emission, derived=derived, rate=data))
    return out


def _taken(own: pysb.Model, emission) -> list[tuple[str, dict, tuple[set[int], set[int], bool]]]:
    """The drivers of a binding's reaction that it takes too, on the binding's ``own`` model: a name
    for each, what its rows say of it, its species, free and in any complex, and whether they say it
    raises the reaction. Mass action does so whatever its rows say, so what the rate reads may fall
    with one that does (S of `kcat*E/(Km + S)`), as long as the net rate does not; of any other,
    what the rate reads beside is theirs to sign."""
    from .mechanisms import _agent_said

    binding, inputs = emission.prefix, {}
    #: What the rate reads by itself, not only in a complex, but for what a regulator stands for.
    read = {(o.reaction_pattern.complex_patterns[0].monomer_patterns[0].monomer.name, i)
            for o in _all_observables(own, emission.rules) for i in o.species} - {
                (_n(a["name"]), i) for on in emission.implied.values() for a in on
                for i in _containing(own, [Agent._from_json(a)])}
    rules = [rx for rx in own.reactions if set(rx["rule"]) & set(emission.rules)]
    for driver in emission.drivers:
        agent = Agent._from_json(driver["agent"])
        holding = _containing(own, [agent])
        if any((_n(agent.name), i) in read or any(rx["reactants"].count(i) > rx["products"].count(i)
                                                  for rx in rules) for i in holding):
            free = _containing(own, [agent], alone=True)
            inputs.setdefault((*map(frozenset, (free, holding)),), []).append((agent, driver))
    out = []
    for (free, holding), of in inputs.items():  # one input, whichever way its rows write it
        (agent, driver), signs = of[0], {driver["sign"] for _, driver in of}
        want, said = signs.pop() if len(signs) == 1 else None, _agent_said(agent)
        out.append((f"c{len(out)}", {
            "want": want, "binding": binding, "agent": said,
            "says": f"by row {', '.join(map(repr, driver['rows']))}, {said} "
                    f"{'raises' if want == 1 else 'lowers'} its reaction"},
            ({*free}, {*holding}, want == 1)))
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


def binding_model(model: pysb.Model, rules, inputs: Iterable[Agent] = ()) -> pysb.Model:
    """``model``'s ``rules`` alone, expanded from one molecule of each pattern they take and of
    each amount their rates read, and of each of ``inputs`` a form they take (S{pS5}, by a rule
    taking S{-pS1}; :func:`_concrete`): the species the binding forms itself, no form another row
    makes (K bound to X by a row `X binds K` beside it)."""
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
    takes = [cp for rule in own.rules for cp in rule.reactant_pattern.complex_patterns if cp]
    reads = [cp for o in _all_observables(own, rules) for cp in o.reaction_pattern.complex_patterns]
    for cp in [*takes, *reads, *_both(own, [*takes, *reads], inputs)]:
        if cp is None or (species := _concrete(own, cp, bonds)) is None or any(
                species.is_equivalent_to(x) for x in seeded):
            continue
        seeded.append(species)
        name = next(n for k in count(len(seeded)) if (n := f"seed_{k}") not in own.components.keys())
        own.add_component(amount := pysb.Parameter(name, 1.0, _export=False))
        own.add_initial(pysb.Initial(species, amount, _export=False))
    _expand(own)
    return own


def _both(model: pysb.Model, takes, inputs) -> list[pysb.ComplexPattern]:
    """Each pattern of ``takes``, of one molecule, as each of ``inputs`` that may be it too."""
    from .mechanisms import agent_pattern

    out = []
    for cp, x in ((cp, x) for cp in takes if len(cp.monomer_patterns) == 1 for x in inputs):
        (mp,), its = cp.monomer_patterns, agent_pattern(model, x)
        same = mp.site_conditions
        if its[0].monomer is mp.monomer and all(
                same.get(site, state) == state for site, state in its[0].site_conditions.items()):
            out.append(pysb.ComplexPattern([
                pysb.MonomerPattern(mp.monomer, {**same, **its[0].site_conditions}, None),
                *its[1:]], None))
    return out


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
        + ("" if reading["want"] > 0 else ", beside what mass action does")
        + ": write it to move the way the chain says"
    )


def _never_negative(e: sympy.Expr) -> bool:
    """Whether ``e`` is shown never negative (:func:`mechanisms._sign`), or each of its parts is."""
    from .mechanisms import _sign

    if e.is_nonnegative or _sign(e) == 1:
        return True
    if isinstance(e, (sympy.Add, sympy.Mul)):
        return all(_never_negative(a) for a in e.args)
    if isinstance(e, sympy.Piecewise):
        return all(_never_negative(branch) for branch, _ in e.args)
    return isinstance(e, sympy.exp) or isinstance(e, sympy.Pow) and _never_negative(e.base)


def _positive(e: sympy.Expr) -> bool:
    """Whether ``e`` is shown above 0, from what its parts are shown to be, a sum's over one
    denominator too."""
    from .mechanisms import SIGN_TERMS, _terms

    if e.is_positive:
        return True
    if isinstance(e, sympy.Add):
        if all(_never_negative(a) for a in e.args) and any(_positive(a) for a in e.args):
            return True
        over, under = sympy.fraction(sympy.together(e))
        return under != 1 and _terms(over) <= SIGN_TERMS and _positive(
            sympy.expand(over)) and _positive(under)
    if isinstance(e, sympy.Mul):
        return all(_positive(a) for a in e.args)
    if isinstance(e, sympy.Pow):
        return _positive(e.base) or bool(e.exp.is_even and e.base.is_nonzero)
    if isinstance(e, sympy.Piecewise):
        return all(_positive(branch) for branch, _ in e.args)
    return isinstance(e, sympy.exp)


def _poles(e: sympy.Expr, swap: dict) -> list[sympy.Expr]:
    """What ``e`` is finite wherever it is above 0: each denominator, each base of a power whose
    exponent, its names as ``swap`` writes them, is not shown never negative, each logarithm's
    argument."""
    return [p.base for p in e.atoms(sympy.Pow) if not _never_negative(p.exp.xreplace(swap))] + [
        f.args[0] for f in e.atoms(sympy.log)]


def _well_posed(value: sympy.Expr) -> bool:
    """Whether J is shown never negative and finite for every value of its names: below 0, or past
    a pole, its sign says nothing of which way the reaction runs (sweep multi108: J(M2=0.5) = -2,
    J(1.5) = +2)."""
    from .mechanisms import SIGN_TERMS, _terms

    def shown(form) -> bool:
        return all(map(_positive, _poles(form, {}))) and _never_negative(form)

    # Over one denominator a pole that cancels goes: `k/(1/X + 1/K)` is `k*K*X/(K + X)`.
    return shown(value) or (_terms(value) <= SIGN_TERMS and shown(sympy.together(value)))


def _closed(value: sympy.Expr, swap: dict, ends: dict) -> Iterator[sympy.Expr]:
    """J (``value``) over the closed ranges of its names, for :func:`_well_posed` to hold of each:
    as ``swap`` writes them, which comes to every value but the upper of the two ``ends`` of each
    (:func:`_ranged`), and there, for each choice of those a pole may be reached by. What is never
    negative short of an end is not at it either, so only a pole asks for that, and only one not
    positive however far its names rise (`1 - e`, not `K + S`). Every number is the decimal it is
    written as: `1 - a - b` is 0 at 0.7 and 0.3. ``nan`` where the choices are more than
    :data:`mechanisms.SIGN_TERMS`."""
    from .mechanisms import SIGN_TERMS

    def exact(e) -> sympy.Expr:
        return e.xreplace({x: sympy.Rational(str(x)) for x in e.atoms(sympy.Float)})

    value, swap = exact(value), {s: exact(e) for s, e in swap.items()}
    ends = {s: [exact(sympy.Float(x)) for x in at] for s, at in ends.items()
            if np.isfinite(at).all()}
    risen = swap | {s: low + sympy.Dummy(nonnegative=True) for s, (low, _) in ends.items()}
    names = sorted({s for pole in _poles(value, swap) if not _positive(pole.xreplace(risen))
                    for s in pole.free_symbols & {*ends}}, key=str)
    if 2 ** len(names) > SIGN_TERMS:
        yield sympy.nan
    for at in product((False, True), repeat=len(names)):
        yield value.xreplace(swap | {s: ends[s][1] for s, top in zip(names, at) if top})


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
            if not any(all(map(_well_posed, closed)) for *_, closed in on):
                data["ill_posed"] = True
            deadline = monotonic() + ROW_SECONDS
            for s in rate.regulators if "ill_posed" not in data else ():
                ways[s] = next((way for r, domain, _ in on if monotonic() < deadline
                                and (way := shown(r, s, domain)) is not None), None)
        except Exception:  # noqa: BLE001 - a sign that breaks is not shown; never a crash
            logger.exception("row %r: signing its regulators failed", prefix)
            data, ways = data | {"failed": True}, {}
    if "coefficients" in data:
        data["coefficients"] = [c | {"way": ways.get(c["by"])} for c in data["coefficients"]]
    kinds = {s: decided(None, ways.get(s))[0] for s in positions}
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
            ) -> tuple[NetRate, dict[str, tuple[float, float]], Iterator[sympy.Expr]]:
    """``rate`` with each parameter as ``problem`` holds it, and the range each name is sampled
    over: a fixed parameter at its value; an estimated one within its bounds, positive where its
    lower bound is or its scale is a log, negative where its upper bound is, of either sign where
    neither (:func:`_ranged`), or, with ``keep``, as it was built where they lie within the values
    it was signed over; a condition input over the values its conditions set and the model's own,
    which holds wherever no period sets it (a pre-equilibration with no condition, a measurement in
    no experiment); ``time`` over :func:`times`, or, with no ``problem``, ``span``. A name
    ``problem`` does not hold keeps the sign it was built with. Last, J with the ends of those
    ranges (:func:`_closed`)."""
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
    swap, domain, ends = {}, {}, {}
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
            swap[symbol], ends[symbol] = _ranged(symbol.name, low, high, domain), (low, high)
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
            swap[symbol], ends[symbol] = _ranged(symbol.name, low, high, domain), (low, high)
    if (span := times(problem) if problem is not None else span) is not None:
        if span[0] < 0:
            swap[TIME], ends[TIME] = _ranged(TIME.name, *span, domain), span
        else:
            domain[TIME.name] = span
    return (replace(rate, value=rate.value.xreplace(swap)), domain,
            _closed(rate.value, swap, ends))


def _model_value(problem, pid: str) -> float:
    """``pid``'s value in ``problem``'s model; NaN where it holds none, which leaves the input of
    either sign."""
    try:
        return float(problem.model.get_parameter_value(pid))
    except Exception:  # noqa: BLE001 - no model, or no such parameter: unknown
        return float("nan")


def _ranged(name: str, low: float, high: float, domain: dict) -> sympy.Expr:
    """A name ranging from ``low`` to ``high``, as what sympy can sign: their value where they are
    one; where both are finite, ``low + (high - low)*u/(1 + u)`` with ``u`` never negative (so
    `1 - e` over `e` in [0, 1] is never negative), which only nears ``high`` (:func:`_closed`);
    else its lower bound plus a name never negative where that bound is not, its upper bound less
    one where that is not positive, and a real name of either sign otherwise; ``domain`` gets the
    range of the name it is written in."""
    if low == high:
        return sympy.Float(low)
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


def resign(record: dict, problem) -> tuple[dict, list[str]]:
    """``record`` (a version's statements record) with each binding's regulators signed again on
    ``problem``'s parameter table, conditions and measurements (:func:`_signed`): the kinds a
    version records are its own bounds', so a bound or a scale an edit changes can change them.
    Never refuses. Returns the record and the keys of the bindings the check failed on (each logged,
    each claiming no direction, their count kept in the record as ``regulator_check_failures`` while
    there are any)."""
    record, failed = deepcopy(record), []
    for key, binding in record["bindings"].items():
        emission = binding["emission"]
        if not (data := emission["rate"]):
            continue
        built = {k: v for k, v in data.items() if k != "failed" or "J" not in data}
        positions = [f"{kind}_{i}" for kind, on in emission["implied"].items()
                     for i in range(len(on))]
        emission["rate"], emission["derived"], _ = _signed(built, positions, key, problem)
        failed += [key] if emission["rate"].get("failed") else []
    if failed:
        record["regulator_check_failures"] = len(failed)
    else:
        record.pop("regulator_check_failures", None)
    return record, failed


def _unseen(rate: NetRate, emission, policy, stated, s: str) -> str:
    """The refusal of a regulator J (``rate``) does not change with."""
    return (
        f"binding {emission.prefix!r}: {policy!r} reads `{_said(s, stated)}`, and the "
        "net rate of its reaction, "
        "its products absent, " + (
            "is 0: what it does needs the product present. Put that on a row of its own"
            if rate.value == 0 else "does not change with it. Write one that does")
        + ", or rewrite the binding's rows"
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
