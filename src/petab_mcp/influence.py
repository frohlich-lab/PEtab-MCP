"""What drives the reaction of a joint binding's rows (:data:`statements.JOIN`), the row joined
last, read off the reaction network of them all.

Each row is built by mass action (the library's own entry where it has one, else INDRA's default,
else a basal step), and BioNetGen expands them into one network: how much of each form each
reaction takes, and what it changes of each (its column of the stoichiometric matrix). More or
less of a form turns the reactions taking it faster or slower, by how many of it they take, and
that changes what they change; so a change goes from row to row, each once, to what the reaction
makes. An input whose changes only ever make more of that is an activator, only less an inhibitor;
one working both ways is unsigned (:meth:`Network.sign`). The rows its changes pass are those it
stands for (:meth:`Network.stands_for`)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from copy import deepcopy
from itertools import count, permutations, product
from math import prod

import numpy as np
import pysb
from indra.assemblers.pysb.assembler import _n, get_monomer_pattern
from indra.statements import (
    ActivityCondition, Agent, BoundCondition, Conversion, ModCondition, SelfModification,
    Statement,
)

from .errors import MechanismError
from .overlap import _split, holds, molecules, partners
from .statements import JOIN, Composed, PopulationTransition, rows_key, taken_and_made

_known: dict[tuple, object] = {}

#: The most species a network is followed with: past it nothing is signed, nor any row refused.
_MOST_SPECIES = 100
#: What rounding leaves of a change.
_NONE = 1e-9


def network(over: tuple[Statement, ...], rows: list[str], composed: Composed | None = None,
            steps: frozenset[int] = frozenset()) -> Network:
    """The :class:`Network` of the chain ``over``, its rows prefixed ``rows``, their reaction the
    one its ``steps`` compose into with the last (``composed``), else the last row's."""
    return _once(Network, over, rows, composed, steps,
                 also="" if composed is None else repr((composed.to_json(), sorted(steps))))


def given_back(over: tuple[Statement, ...]) -> dict[tuple[int, int], set[str]]:
    """The catalysts a row of ``over`` gives back to a row feeding it, no nearer the last, by
    ``(giver, taker)`` positions: taken and given back each beside another molecule (E of ``E + S1
    -> EP + P1``, ``EP + S2 -> E + P2``; not EP)."""
    return _once(_found_feeds, over)[0]


def feeders(over: tuple[Statement, ...], k: int) -> dict[int, set[str]]:
    """The rows but the last feeding row ``k`` of ``over``, and what: a molecule it takes, made or
    changed into what it takes, or carried on to it so changed (a move of what a kinase
    phosphorylated), but a catalyst one gives back (:func:`given_back`)."""
    given, feeds = _once(_found_feeds, over)
    back = {j: {n for (g, _), v in given.items() if g == j for n in v} for j in range(len(over))}
    return {j: names - back[j] for (j, i), names in feeds.items() if i == k and names - back[j]}


def _once(find, over: tuple[Statement, ...], *more, also: str = ""):
    """``find(over, *more)``, found once per chain and ``also``."""
    if (key := (find.__name__, also, rows_key(over))) not in _known:
        if len(_known) > 512:
            _known.clear()
        _known[key] = find(over, *more)
    return _known[key]


def _found_feeds(over: tuple[Statement, ...]) -> tuple:
    """What :func:`given_back` and :func:`feeders` say of a chain ``over``, its rows read as one
    (:func:`_chained`)."""
    from .constraints import _subject
    from .mechanisms import _bound_both, _compatible, _feeds, _given, _one, _roles

    end, back = len(over) - 1, _roles(over)[0]
    over = _chained(tuple(deepcopy(stmt) for stmt in over))  # rows may share an agent
    given = [_given(*_bound_both(s)) for s in over]
    takes = [[*_bound_both(s)[0], *([c] if (c := _subject(s)) is not None else [])] for s in over]

    def carries(j: int, k: int, m: Agent, c: set | None) -> bool:
        """Whether row ``k`` leaves ``m`` in the states ``c`` row ``j`` turned it to, turning
        others, for a row reading both that ``j`` does not turn back (two kinases of AKT{pT308,
        pS473})."""
        return any(c and d and not c & d and _feeds([(m, c)], y) and _feeds([(o, d)], y)
                   for o, d in given[k] for i, reads in enumerate(takes)
                   if i != k and i not in back.get(j, ()) for y in reads)

    def feed(j: int, k: int) -> set[str]:
        """The molecules row ``j`` feeds row ``k`` (:func:`mechanisms._feeds`), or ``k`` carries on.
        A way back feeds no row it turns back (:func:`mechanisms._roles`)."""
        return set() if k in back.get(j, ()) else {
            _n(m.name) for m, c in given[j] for t in takes[k]
            if _feeds([(m, c)], t) or _one(m, t) and carries(j, k, m, c)}

    feeds = {(j, k): feed(j, k) for j in range(end) for k in range(end + 1) if j != k}

    sides = [taken_and_made(s) for s in over]
    near = {end: 0}  # each row's fewest feeds to the last
    while grew := {j: 1 + min(near[k] for k in near if feeds[(j, k)]) for j in set(range(end))
                   - near.keys() if any(feeds[(j, k)] for k in near)}:
        near |= grew

    def carried(j: int, k: int) -> set[str]:
        """What row ``j`` gives back to row ``k`` feeding it, a catalyst of theirs,
        in a form ``k`` takes; ``k`` no nearer the last row, nor ``j`` its way back."""
        far = near.get(k, end + 1) >= near.get(j, end + 1)
        if not feeds[(k, j)] or not far or k in back.get(j, ()):
            return set()
        if len(sides[k][0]) < 2 or sum(e > 0 for _, e in sides[j][1]) < 2:
            return set()
        return {_n(x.name) for x, e in sides[j][1] if e > 0 and any(
            _compatible(x, t, set()) for t in sides[k][0] if t.name == x.name)}

    returned = {(j, k): names for j in range(len(over)) for k in range(end) if j != k
                if (names := carried(j, k))}
    return returned, feeds


class Network:
    """The reaction network of a chain's rows, asked what drives their reaction (see the module
    docstring)."""

    def __init__(self, over: tuple[Statement, ...], rows: list[str],
                 composed: Composed | None = None, steps: frozenset[int] = frozenset()):
        self.end = len(over) - 1
        from .mechanisms import named_agents

        self.model, emissions = _built(over, rows)
        self.rows = [{_n(a.name) for a in named_agents(s)} for s in over]
        self._known: dict[int, dict] = {}
        #: Whether its rows make too many forms to follow (:data:`_MOST_SPECIES`).
        self.large = not self._expand()
        #: The rows that drive the reaction, or make it.
        self.leads = set(range(len(over)))
        if self.large:
            return
        self._react({r: i for i, e in enumerate(emissions) for r in e.rules})
        self._aim(self.model.rules[emissions[-1].rules[0]], composed, steps)
        self._cut()
        #: The steps of the reaction, which turn with its last row.
        self.steps = steps | {self.end}
        self.leads = {self.end, *(j for j in range(self.end) if any(
            self._trails(j, np.eye(len(self.net))[r]) for r in np.nonzero(
                (self.row == j) & self.on & self.live)[0]))}

    def _expand(self) -> bool:
        """The species the rows make of each molecule free, and of each complex they take and
        none of them binds, in every mix of the states they write its molecules in and those they
        start in; whether they are few enough to follow."""
        from .problem_sbml import _expand
        from .regulation import _concrete

        model, bonds = self.model, partners(self.model)
        made = {site for rule in model.rules for site in _bonded(rule.product_pattern)
                - _bonded(rule.reactant_pattern)}
        taken = [cp for rule in model.rules for cp in rule.reactant_pattern.complex_patterns
                 if cp is not None and not _bonded([cp]) <= made]
        states = {m.name: {site: {start[0]} for site, start in m.site_states.items()}
                  for m in model.monomers}
        for mp in (mp for rule in model.rules for side in (
                rule.reactant_pattern, rule.product_pattern) for cp in side.complex_patterns
                if cp is not None for mp in cp.monomer_patterns):
            for site, value in mp.site_conditions.items():
                if (state := _split(value)[0]) is not None:
                    states[mp.monomer.name][site].add(state)
        if sum(prod(map(len, sites.values())) for sites in states.values()) > _MOST_SPECIES:
            return False
        def mixed(cp: pysb.ComplexPattern) -> Iterator[pysb.ComplexPattern]:
            """``cp`` in every mix of its molecules' states, its bonds as they are."""
            each = [states[mp.monomer.name] for mp in cp.monomer_patterns]
            for mix in product(*(product(*map(sorted, sites.values())) for sites in each)):
                yield pysb.ComplexPattern([mp.monomer(**mp.site_conditions | {
                    site: (state, bond) if (bond := _split(mp.site_conditions.get(site))[1])
                    is not None else state for site, state in zip(sites, values)})
                    for mp, sites, values in zip(cp.monomer_patterns, each, mix)], cp.compartment)

        seeds: list[pysb.ComplexPattern] = []
        for cp in (x for cp in [*(pysb.as_complex_pattern(model.monomers[name]())
                                  for name in states), *taken] for x in mixed(cp)):
            if (x := _concrete(model, cp, bonds)) is None or any(
                    x.is_equivalent_to(y) for y in seeds):
                continue
            seeds.append(x)
            model.add_component(one := pysb.Parameter(f"seed__{len(seeds)}", 1.0, _export=False))
            model.add_initial(pysb.Initial(x, one, _export=False))
        # No complex grows past what the rows write: a dimer where one does, of what it binds too.
        most = max(Counter(mp.monomer.name for mp in cp.monomer_patterns).most_common(1)[0][1]
                   for cp in (*seeds, *(cp for rule in model.rules for side in (
                       rule.reactant_pattern, rule.product_pattern) for cp in side.complex_patterns
                       if cp is not None)))
        _expand(model, dict.fromkeys((m.name for m in model.monomers), most))
        self.species = [molecules(pysb.as_complex_pattern(x)) for x in model.species]
        return len(self.species) <= _MOST_SPECIES

    def _react(self, row_of: dict[str, int]) -> None:
        """Each reaction: what it takes (``takes``) and changes (``net``) of each species; its
        rule's way (``way``) and row (``row``); whether it is the row's own, not a binding letting
        go (``on``); and in how many ways it turns (``scale``: a dimer acts as each of its two
        would alone, and two that differ meet either way round). Of each way, how often each
        species holds each complex it takes (``held``), which of these it leaves as they are, its
        catalysts (``kept``), and which each species is taken as (``slots``)."""
        model, n = self.model, len(self.species)
        ways: dict[tuple[str, bool], int] = {}
        self.net = np.zeros((len(model.reactions), n))
        self.way = np.array([ways.setdefault((r["rule"][0], r["reverse"][0]), len(ways))
                             for r in model.reactions], int)
        sides = [(r.product_pattern, r.reactant_pattern)[::1 if back else -1]
                 for name, back in ways for r in [model.rules[name]]]
        self.held = [[self._holding(cp) for cp in taken.complex_patterns if cp is not None]
                     for taken, _ in sides]
        self.kept = [[n for n, cp in enumerate(cp for cp in taken.complex_patterns
                                               if cp is not None)
                      if str(cp) in map(str, made.complex_patterns)] for taken, made in sides]
        self.slots = np.zeros((len(self.net), max(map(len, self.held)) or 1, n))
        self.scale = np.array([float(r["rate"].as_coeff_Mul()[0]) for r in model.reactions])
        alike: dict[tuple, list[int]] = {}  # one way on the same species, making different ones
        for i, r in enumerate(model.reactions):
            alike.setdefault((self.way[i], *sorted(r["reactants"])), []).append(i)
            np.add.at(self.net[i], list(r["products"]), 1)
            np.add.at(self.net[i], list(r["reactants"]), -1)
            each = {xs: float(np.prod([held[x] for held, x in zip(self.held[self.way[i]], xs)]))
                    for xs in permutations(r["reactants"])}
            each = {xs: times for xs, times in each.items() if all(  # its catalyst it leaves
                self.net[i, xs[n]] >= 0 for n in self.kept[self.way[i]])} or each
            for xs, times in each.items():
                self.slots[i, range(len(xs)), xs] += times / sum(each.values())
        for (_, *xs), on in alike.items():
            held = self.held[self.way[on[0]]]
            self.scale[on] *= sum(np.prod([of[x] for of, x in zip(held, order)])
                                  for order in set(permutations(xs))) / self.scale[on].sum()
        self.takes = self.slots.sum(1)
        names = list(ways)
        self.row = np.array([row_of[names[w][0]] for w in self.way], int)
        first = {}  # a row's rule turning back an earlier one of it is a binding letting go
        for row, way, change in zip(self.row, self.way, self.net):
            first.setdefault((row, change.tobytes()), way)
        lets_go = {way for row, way, change in zip(self.row, self.way, self.net)
                   if names[way][1] or way > first.get((row, (0 - change).tobytes()), way)}
        self.on = np.array([way not in lets_go for way in self.way], bool)
        self.last = (self.row == self.end) & self.on

    def _holding(self, cp) -> np.ndarray:
        """How often each species holds the pattern ``cp``."""
        pattern = molecules(pysb.as_complex_pattern(cp))
        return np.array([holds(x, pattern) for x in self.species], float)

    def _aim(self, rule: pysb.Rule, composed: Composed | None, steps: frozenset[int]) -> None:
        """What is asked after (``goals``, how much each species holds of it): what the reaction
        makes, as the last row's ``rule`` makes it, but, beside something else, what is left
        inactive, spent, or a row that is none of its ``steps`` makes without the rest (ADP).
        Making nothing, what is gone of what the last row takes, counted as one more species,
        whichever row's reactions take it away, in a form that row or a step takes."""
        same = {str(cp) for cp in rule.reactant_pattern.complex_patterns}
        goals = [cp for cp in rule.product_pattern.complex_patterns
                 if cp is not None and str(cp) not in same]
        goals = [cp for cp in goals if all(
            _split(v)[0] != "inactive" for x in cp.monomer_patterns
            for v in x.site_conditions.values())] or goals
        #: Whether one row makes all of them, else each its own step.
        self.together = True
        if composed is not None and goals:
            makes = [get_monomer_pattern(self.model, x) for x, e in composed.makes if e >= 0]
            made = np.array([self._holding(x) for x in makes]).any(0)
            goals = [cp for cp in goals if (self._holding(cp) * made).any()]
            self.together = bool(goals)
            goals = goals or makes
        self.goals = [w for x in goals if (w := np.sign(self._holding(x))).any()]
        beside = [[(self.net[(self.row == j) & self.on] @ w > 0).any() for w in self.goals]
                  for j in set(range(self.end)) - steps]
        self.goals = [w for i, w in enumerate(self.goals)
                      if all(all(made) or not made[i] for made in beside)] or self.goals
        if self.goals:
            return
        kinds = sorted({m[0] for x in self.species for m in x})
        net = self.net @ np.array([[sum(m[0] == n for m in x) for n in kinds]
                                   for x in self.species], float)
        taken = (self.takes[np.isin(self.row, [*steps, self.end]) & self.on] > 0).any(0)
        gone = self.last | (net <= 0).all(1) & (net[:, (net[self.last] < 0).all(0)] < 0).all(1) & (
            self.net[:, taken] < 0).any(1)
        self.species.append([])
        self.net = np.column_stack([self.net, gone])
        self.takes = np.column_stack([self.takes, 0 * gone])
        self.slots = np.concatenate([self.slots, 0 * self.slots[:, :, :1]], 2)
        self.held = [[np.append(held, 0) for held in taken] for taken in self.held]
        self.goals = [np.eye(len(self.species))[-1]]

    def _cut(self) -> None:
        """Which reactions turn (``live``): the last row's, and those of forms there without
        undoing what it makes. Each molecule is there as it starts, as is each other form a row
        takes that no reaction makes of these, and what is made of them."""
        def starts(x: pysb.ComplexPattern) -> bool:
            return len(x.monomer_patterns) == 1 and all(
                _split(mp.site_conditions.get(site))[0] == states[0]
                for mp in x.monomer_patterns for site, states in mp.monomer.site_states.items())

        def grown(there: np.ndarray, turning: np.ndarray) -> np.ndarray:
            while (more := there | (self.net[turning & ~(self.takes[:, ~there] > 0).any(1)] > 0
                                    ).any(0)).sum() > there.sum():
                there = more
            return there

        species, n, goal = self.model.species, len(self.species), np.any(self.goals, 0)
        there = np.array([i < len(species) and starts(species[i]) for i in range(n)])
        there |= (np.arange(n) < len(self.model.initials)) & ~grown(
            there, np.ones(len(self.net), bool))
        there = grown(there, ~((self.net < 0) & goal).any(1)) | goal
        self.live = self.last | ~(self.takes[:, ~there] > 0).any(1)

    def _forms(self, x: Agent) -> list[int]:
        """The species that are ``x``: bound to nothing it does not write, where any is."""
        every = np.nonzero(self._holding(get_monomer_pattern(self.model, x)))[0].tolist()
        return [i for i in every if len(self.species[i]) == 1] or every

    def sign(self, x: Agent, rows: set[int] | None = None) -> int | None:
        """The sign more of ``x``, in each form it stands for, drives the reaction with, ``None``
        where both; of what the reaction takes, as ``rows`` alone see more of it."""
        if self.large:
            return None
        signs = _joined(got for i in self._forms(x) for j, got in self._from(i).items()
                        if rows is None or j in rows)[1]
        return next(iter(signs)) if signs and len(signs) == 1 else None

    def stands_for(self, x: Agent) -> dict[int, set[int]]:
        """For each row ``x`` takes part in that leads to the last, the rows on its trails there,
        itself but not the last."""
        if self.large:
            return {j: set(range(self.end)) for j, names in enumerate(self.rows)
                    if _n(x.name) in names}
        out: dict[int, set[int]] = {}
        for i in self._forms(x):
            for j, (rows, _) in self._from(i).items():
                out.setdefault(j, set()).update(rows)
        return out

    def _from(self, x: int) -> dict[int, tuple[set[int], frozenset[int]]]:
        """For each row more of the species ``x`` turns that leads to the last, its trails."""
        if x not in self._known:
            more = np.eye(len(self.species))[x]
            got = {j: _joined(self._trails(j, turns, x) for turns, _ in self._driven(
                j, more, more)) for j in sorted(set(self.row[self.live & (self.takes[:, x] > 0)]))}
            self._known[x] = {int(j): on for j, on in got.items() if on[1] is not None}
        return self._known[x]

    def _trails(self, first: int, turned: np.ndarray, x: int | None = None
                ) -> tuple[set[int], frozenset[int]] | None:
        """The rows but the last a change of the reactions of row ``first``, by how much each is
        ``turned``, passes on its way to the last, and the signs it drives the reaction with: up
        where it leaves more of all the reaction makes (of any, each its own step), down where less
        of any. ``None`` where it does not get there.

        A row is driven by what those before it change between them, the one before it some of
        that: what one of them only gives back drives nothing (S{-pS1}, back from a phosphatase,
        its kinase), nor, between two steps of the reaction, what both use up (the ICT and NAD of
        IDH3, and of IDH2 with NNT), as each asks for it (a kinase of PIP2 uses up no
        AKT{!PIP2}). A row turning as fast as before, but on other forms, hands a change on (a move
        of ERK in any state, after its kinase), to what the row making it does not drive itself.
        Past the last row go only the reaction's steps. Of more of the species ``x``, what comes
        back to it round a loop passes the loop's rows, but tells no sign."""
        rows: set[int] = set()
        signs: set[int] = set()
        led, seen = False, set()

        def reach(on: frozenset[int], turned: np.ndarray, total: np.ndarray, tells: bool) -> None:
            nonlocal led
            made = [self.net[turned] @ w for w in self.goals]
            left = [w @ total for w in self.goals]
            told = [1] * (all if self.together else any)(e > _NONE for e in left) + [
                -1] * any(e < -_NONE for e in left)
            if self.end in on or told and any((e > 0).any() for e in made):
                led = True
                rows.update(on - {self.end})
            if tells and any(e.any() for e in made):
                signs.update(told)

        def go(on: frozenset[int], total: np.ndarray, new: np.ndarray, spent: np.ndarray,
               lately: np.ndarray, maker: int | None, by: int, tells: bool) -> None:
            if (key := (on, total.tobytes(), new.tobytes(), spent.tobytes(), maker, tells)) in seen:
                return
            seen.add(key)
            for k in (self.steps if self.end in on else set(range(self.end + 1))) - on:
                back = None if x is None else (x, 0 if tells else max(total[x], 0) or min(
                    total[x] + max(-start[x], 0), 0))
                for turns, faster in self._driven(k, total, new, spent, lately, back):
                    turned, then = np.nonzero(turns)[0], turns @ self.net
                    if faster and maker is not None and self._drives(maker, k):
                        continue
                    if faster:
                        reach(on | {k}, turned, total + then, tells)
                    uses = turns * self.on * (k in self.steps)
                    go(on | {k}, total + then, then, spent + uses, uses,
                       None if faster else by if maker is None else maker, k, tells)

        start = turned @ self.net
        reach(frozenset({first}), np.nonzero(turned)[0], start, True)
        uses = turned * self.on * (first in self.steps)
        for tells in (True, False)[:1 if x is None else 2]:
            go(frozenset({first}), start, start, uses, uses, None, first, tells)
        return (rows, frozenset(signs)) if led else None

    def _driven(self, k: int, change: np.ndarray, lately: np.ndarray,
                spent: np.ndarray | None = None, spent_lately: np.ndarray | None = None,
                back: tuple[int, float] | None = None) -> list[tuple[np.ndarray, bool]]:
        """How row ``k`` turns on the ``change``, ``lately`` some of it, by each complex it takes
        and what it takes beside (a catalyst, on all its row takes at once: CBL degrades EGFR in
        every state): how much more each reaction turns, using up no more than the
        change brings, and whether faster or slower between them. But for what both it and the steps
        turned (``spent``, each reaction's turns, ``spent_lately`` of ``lately``) use up of that
        complex, and with species ``back[0]`` changed by ``back[1]``."""
        out, own = [], (self.net[(self.row == k) & self.on] < 0).any(0) & (k in self.steps)
        for w in sorted({self.way[r] for r in np.nonzero((self.row == k) & self.live)[0]}):
            for slot, held in enumerate(self.held[w]):
                total, new = change.copy(), lately
                if spent is not None and own.any():
                    takers = self.net @ held < 0
                    uses = np.minimum(self.net[takers], 0) * own
                    total -= spent[takers] @ uses
                    new = lately - spent_lately[takers] @ uses
                if back is not None:
                    total[back[0]] = back[1]
                if not (held * new).any():
                    continue
                faster = abs(held @ total) > _NONE and abs(held @ new) > _NONE
                beside: dict[bytes, list[tuple[int, int]]] = {}
                for i in np.nonzero(held * total)[0]:
                    for r in np.nonzero((self.way == w) & self.live & (self.takes[:, i] > 0))[0]:
                        rest = self.takes[r].copy()
                        rest[i] -= 1
                        beside.setdefault(b"" if slot in self.kept[w] else rest.tobytes(), []
                                          ).append((r, i))
                for these in beside.values():
                    turns = np.zeros(len(self.net))
                    for r, i in these:
                        turns[r] += total[i] * self.scale[r] * self.slots[r, slot, i]
                    if (abs(then := turns @ self.net) > _NONE).any():
                        most = max(1, *(-then[i] / total[i] for _, i in these))
                        out.append((turns / most, faster))
        return out

    def _drives(self, j: int, k: int) -> bool:
        """Whether what row ``j`` changes itself makes row ``k`` turn faster or slower."""
        return any((self.net[(self.row == j) & self.on & self.live] @ held).any()
                   for w in {self.way[r] for r in np.nonzero(self.row == k)[0]}
                   for held in self.held[w])


def _joined(trails) -> tuple[set[int], frozenset[int] | None]:
    """The rows and the signs of all the ``trails`` that lead to the last row, none ``None``."""
    led = [on for on in trails if on is not None and on[1] is not None]
    return (set().union(*(rows for rows, _ in led)),
            frozenset().union(*(signs for _, signs in led)) if led else None)


def _bonded(side) -> set[tuple[str, str]]:
    """The sites the complexes of ``side``, a rule's or a list, write bound."""
    return {(mp.monomer.name, site) for cp in getattr(side, "complex_patterns", side)
            if cp is not None for mp in cp.monomer_patterns
            for site, value in mp.site_conditions.items() if _split(value)[1] is not None}


def _claimed(stmt: Statement) -> tuple:
    """What ``stmt`` claims, whatever type or member writes it (`A -> B` and `A becomes B`; `A
    binds D` and `A + D -> D{!A}`): what it takes and makes, and by what; a self-modification's
    type, which says whose the enzyme is."""
    from .constraints import _subject
    from .mechanisms import _bound_both
    from .statements import name_key

    taken, made = _bound_both(stmt)
    return (name_key(c) if (c := _subject(stmt)) is not None else None,
            type(stmt).__name__ if isinstance(stmt, SelfModification) or not made else None,
            tuple(sorted(map(name_key, taken))), tuple(sorted((name_key(a), e) for a, e in made)))


def alone(stmt: Statement, policy: str, prefix: str, library=None) -> dict[str, str]:
    """The rules entry ``policy`` (of ``library``, else the package's) builds for ``stmt`` alone,
    as row ``prefix``, each by name to what it writes; none where it refuses it. Two rows' rules of
    one name and alike are one rule (the dissociation of `GRB2 binds EGFR{pY1068}` and of `GRB2
    binds EGFR{pY1173}`)."""
    from .mechanisms import REGISTRY, _emit

    try:
        model, (emission,), *_ = _emit([(stmt, policy, prefix, None, None)], {},
                                       REGISTRY if library is None else library)
    except MechanismError:
        return {}
    return {r: str(model.rules[r].rule_expression) for r in emission.rules}


def _chained(over: tuple[Statement, ...]) -> tuple[Statement, ...]:
    """``over`` as the chain reads it, each molecule as its row writes it, an enzyme or a controller
    too: RAF's phosphorylation drives MEK's step where that writes ``MEK{pS218}``, AKT's no
    ``FOXO{@nucleus}``. Activity alone is read unwritten: a subject whose activity another row but
    the last turns acts active (``EGF activates EGFR``), as does a molecule made new that control
    rows only turn off (``XIAP inhibits CASP3``)."""
    from .constraints import _subject
    from .mechanisms import _CONTROL, _facets, _turns

    turns = [_turns(s) for s in over]
    writes = []
    for j, row in enumerate(over):
        taken, given = taken_and_made(row)
        new = [m for m, e in given if e > 0 and all(t.name != m.name for t in taken)]
        subject = _subject(row)
        for agent in row.real_agent_list():
            name, stated = agent.name, _facets(agent)
            if any(agent is m for m in new):  # active, where control rows only turn it off
                given = {(k, v) for i, s in enumerate(over) if isinstance(s, _CONTROL)
                         for k, v in turns[i].get(name, {}).items() if k not in stated}
                writes += [(agent, k, True) for k, v in given if v is False and (
                    k, True) not in given]
            elif agent is subject and agent.activity is None:
                kinds = {k for i, s in enumerate(over[:-1]) if i != j
                         for k in turns[i].get(name, {}) if k[0] == "activity"}
                if len(kinds) == 1 and not kinds & turns[j].get(name, {}).keys():
                    writes += [(agent, *kinds, True)]
    for agent, key, value in writes:
        _write(agent, key, value)
    return tuple(map(_written_out, over))


def _written_out(row: Statement) -> Statement:
    """``row``, written out on each side of a conversion what only the other writes of a molecule:
    a state it takes it in stays, one it makes it in it takes in the other value, a bond it makes
    it takes unmade; the partner in that bond alike (as :func:`complete` completes its rule)."""
    from .mechanisms import _facets

    if isinstance(row, Conversion):
        left, right = list(row.obj_from), row.obj_to
    elif isinstance(row, PopulationTransition):
        left, right = [row.source], [row.target]
    else:
        return row
    partners = [(b.agent, [m]) for m in right for b in m.bound_conditions if b.is_bound]
    for m, to in [*((m, [b.agent for b in m.bound_conditions if b.is_bound])
                    for m in right), *partners]:
        if (t := next((t for t in left if t.name == m.name), None)) is None:
            continue
        left.remove(t)
        was, now = _facets(t), _facets(m)
        for key in was.keys() - now.keys():
            _write(m, key, was[key])
        for key in now.keys() - was.keys():
            if isinstance(now[key], bool):
                _write(t, key, not now[key])
        held = {b.agent.name for b in t.bound_conditions}
        t.bound_conditions += [
            BoundCondition(Agent(o.name), False) for o in to if o.name not in held]
    return row


def _write(agent, key: tuple, value) -> None:
    """Write state ``key`` (:func:`mechanisms._facets`) on ``agent`` as ``value``."""
    if key[0] == "mod":
        agent.mods.append(ModCondition(*key[1:], value))
    elif key[0] == "activity":
        agent.activity = ActivityCondition(key[1], value)
    elif key[0] == "location":
        agent.location = value


def complete(rules: Iterable[pysb.Rule]) -> None:
    """Pair each product molecule of ``rules`` with the reactant molecule it carries over
    (BioNetGen pairs them by type, in order, where both state the same sites, and refuses a molecule
    made new short of a site): a reactant leaving out a state the product writes takes it in
    another (``A becomes A{pS1}`` takes ``A{-pS1}``), and a product leaving out a site the reactant
    states is written in full, unstated sites as it starts (``A{pS1} becomes A``)."""
    from .mechanisms import default_state

    for rule in rules:
        sides = (rule.reactant_pattern, rule.product_pattern)
        written: list[dict[str, list[dict]]] = [{}, {}]
        for side, out in zip(sides, written):
            for cp in side.complex_patterns:
                for mp in cp.monomer_patterns if cp is not None else ():
                    out.setdefault(mp.monomer.name, []).append(mp.site_conditions)

        def full(mp: pysb.MonomerPattern, theirs: dict, product: bool) -> pysb.MonomerPattern:
            if product:
                return mp.monomer(**(default_state(mp.monomer) | mp.site_conditions)) \
                    if set(theirs) - set(mp.site_conditions) else mp
            start = default_state(mp.monomer)
            other = {site: next(x for x in [start.get(site), *mp.monomer.site_states[site]]
                                if x is not None and x != state)
                     for site, value in theirs.items() if site not in mp.site_conditions
                     and isinstance(state := _split(value)[0], str)
                     and len(mp.monomer.site_states.get(site, ())) > 1}
            return mp.monomer(**(mp.site_conditions | other)) if other else mp

        for at, (side, theirs) in enumerate(zip(sides, written[::-1])):
            seen: dict[str, int] = {}

            def paired(mp: pysb.MonomerPattern) -> pysb.MonomerPattern:
                n = seen[mp.monomer.name] = seen.get(mp.monomer.name, -1) + 1
                mine = theirs.get(mp.monomer.name, [])
                return full(mp, mine[n], bool(at)) if n < len(mine) else mp

            completed = pysb.ReactionPattern([
                None if cp is None else pysb.ComplexPattern(
                    [paired(mp) for mp in cp.monomer_patterns], cp.compartment)
                for cp in side.complex_patterns])
            if at:
                rule.product_pattern = completed
            else:
                rule.reactant_pattern = completed
                written[0] = {}
                for cp in completed.complex_patterns:
                    for mp in cp.monomer_patterns if cp is not None else ():
                        written[0].setdefault(mp.monomer.name, []).append(mp.site_conditions)


def _built(over: tuple[Statement, ...], rows: list[str]) -> tuple[pysb.Model, list]:
    """The rows ``over``, prefixed ``rows``, each built alone, as the chain reads them, in one model
    (:func:`_chained`), and what each emits."""
    from .mechanisms import (
        BASAL, INDRA_DEFAULT, MASS_ACTION, REGISTRY, _emit, _state_unwritten,
    )

    binding = JOIN.join(rows)
    over = _chained(tuple(deepcopy(stmt) for stmt in over))  # rows may share an agent
    keys = [_claimed(_state_unwritten(s)) for s in over]
    if twins := next(((rows[keys.index(k)], rows[i]) for i, k in enumerate(keys)
                      if keys.index(k) != i), None):
        raise MechanismError(
            f"binding {binding!r}: rows {twins[0]!r} and {twins[1]!r} are one statement once the "
            "other rows turn what they act on, as the chain reads them: merge the two "
            "rows, or bind one apart"
        )
    built, named = [], {}
    for i, s in enumerate(over):
        built_by = {p: rules for p in (MASS_ACTION, INDRA_DEFAULT, BASAL)
                    if (type(s).__name__, p) in REGISTRY and (rules := alone(s, p, rows[i]))}
        policy = next((p for p, rules in built_by.items()
                       if all(named.get(r, (None, e))[1] == e for r, e in rules.items())), None)
        if policy is None and built_by:
            twin = next(named[r][0] for rules in built_by.values() for r in rules if r in named)
            raise MechanismError(
                f"binding {binding!r}: rows {twin!r} and {rows[i]!r} build two INDRA rules of one "
                "name, which INDRA names by its agents' tags but not their `-` (`B{-pS10}` as "
                "`B{pS10}`), so no path through both can be traced: merge them into one row that "
                "leaves that state unwritten (`B`)"
            )
        if policy is None:
            made = (f" (`{s.subj.name} increases {s.obj_to[0].name}`)" if isinstance(s, Conversion)
                    and s.subj and not s.obj_from and len(s.obj_to) == 1 else "")
            raise MechanismError(
                f"binding {binding!r}: row {rows[i]!r}, a {type(s).__name__}, builds no rule under "
                "the library's own entries, so no path through it can be traced: write it as a "
                f"statement they build{made}, or bind it apart"
            )
        built.append((s, policy, rows[i]))
        named |= {r: (rows[i], e) for r, e in built_by[policy].items() if r not in named}
    # Built, not assembled: a rule two rows build alike is built once (:func:`alone`), where a
    # model would refuse the later row's constant as read by nothing.
    model, emissions, *_ = _emit([(*b, None, None) for b in built], {}, REGISTRY)
    complete(model.rules)
    _whole(model)
    return model, emissions


def _whole(model: pysb.Model) -> None:
    """Each bond to any partner written as the partner the rules bond that site to, where they bond
    it to one alone: what a row reads a molecule bound to counts too (SC of `S{!SC}`), and goes
    with it where a conversion takes it away, as BioNetGen deletes the whole species."""
    bonds = partners(model)

    def whole(cp: pysb.ComplexPattern) -> pysb.ComplexPattern:
        mps, numbers = list(cp.monomer_patterns), count(100)
        for i, mp in enumerate(cp.monomer_patterns):
            for site, value in mp.site_conditions.items():
                state, bond = _split(value)
                ends = bonds.get((mp.monomer.name, site), set())
                if bond is not pysb.ANY or len(ends) != 1:
                    continue
                (name, theirs), n = next(iter(ends)), next(numbers)
                j = next((j for j, other in enumerate(mps) if j != i and other.monomer.name == name
                          and theirs not in other.site_conditions), len(mps))
                mps[j:j + 1] = [model.monomers[name](**(
                    (mps[j].site_conditions if j < len(mps) else {}) | {theirs: n}))]
                mps[i] = mps[i].monomer(**(mps[i].site_conditions | {
                    site: n if state is None else (state, n)}))
        return pysb.ComplexPattern(mps, cp.compartment)

    for rule in (r for r in model.rules if not r.delete_molecules):
        rule.reactant_pattern, rule.product_pattern = (pysb.ReactionPattern(
            [None if cp is None else whole(cp) for cp in side.complex_patterns])
            for side in (rule.reactant_pattern, rule.product_pattern))
