"""What drives the reaction of a joint binding's rows (:data:`statements.JOIN`), read off the
reaction network of them all, in whatever order they are joined.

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
from collections.abc import Callable, Iterable, Iterator, Sequence
from copy import deepcopy
from dataclasses import replace
from itertools import count, permutations, product
from math import prod

import numpy as np
import pysb
from pysb import RuleExpression
from indra.assemblers.pysb.assembler import _n, get_binding_site_name, get_site_pattern
from indra.statements import (
    ActivityCondition, Agent, BoundCondition, Conversion, ModCondition, SelfModification,
    Statement,
)
from scipy.optimize import linprog

from .errors import MechanismError
from .overlap import _split, holds, molecules, partners
from .statements import JOIN, Composed, PopulationTransition, rows_key, taken_and_made

_known: dict[tuple, object] = {}

#: The most species a network is followed with: past it nothing is signed, nor any row refused.
_MOST_SPECIES = 100
#: The most it is expanded to: past it a chain is refused.
_MOST_EXPANDED = 400
#: The most pairs of flux modes combined at once: past it too.
_MOST_PAIRS = 10_000
#: What rounding leaves of a change.
_NONE = 1e-9


def network(over: tuple[Statement, ...], rows: list[str], composed: Composed,
            steps: frozenset[int]) -> Network:
    """The :class:`Network` of the chain ``over``, its rows prefixed ``rows``, their reaction the
    one its ``steps`` add up to (``composed``)."""
    return _once(Network, over, rows, composed, steps,
                 also=repr((composed.to_json(), sorted(steps))))


def reactions(over: tuple[Statement, ...], rows: list[str] | None = None) -> Reactions:
    """The :class:`Reactions` of the chain ``over``, its rows prefixed ``rows``."""
    return _once(Reactions, over, rows or [f"r{i}" for i in range(len(over))])


def ways_back(over: tuple[Statement, ...], steps: Iterable[int], takes: Iterable[Agent] = ()
              ) -> dict[int, set[int]]:
    """:meth:`Reactions.ways_back` of a chain ``over``, its reaction the ``steps``' and taking
    ``takes``; none of one too large to expand."""
    return _once(_found_back, over, {*steps}, [*takes], also=_said_all(steps, takes))


def _found_back(over: tuple[Statement, ...], steps: set[int], takes: list[Agent]
                ) -> dict[int, set[int]]:
    return {} if (net := reactions(over)).large else net.ways_back(net.taken(takes), steps)


def given_back(over: tuple[Statement, ...], steps: Iterable[int], takes: Iterable[Agent] = ()
               ) -> dict[tuple[int, int], set[str]]:
    """The catalysts a row of ``over`` gives back to a row leading to it, by ``(giver, taker)``
    positions: taken and given back each beside another molecule (E of ``E + S1 -> EP + P1``, ``EP +
    S2 -> E + P2``). Its reaction is the ``steps``' and takes ``takes``."""
    return _once(_found_feeds, over, {*steps}, [*takes], also=_said_all(steps, takes))[0]


def feeders(over: tuple[Statement, ...], k: int, steps: Iterable[int], takes: Iterable[Agent] = ()
            ) -> dict[int, dict[int, str]]:
    """The rows feeding row ``k`` of ``over``, and what, by its position among what that takes: a
    molecule made or changed into what it takes, or carried on to it so changed (a move of what a
    kinase phosphorylated), but a catalyst it gives back to it (:func:`given_back`)."""
    given, feeds = _once(_found_feeds, over, {*steps}, [*takes], also=_said_all(steps, takes))
    return {j: left for (j, i), fed in feeds.items() if i == k
            and (left := {at: n for at, n in fed.items() if n not in given.get((j, i), ())})}


def _said_all(steps: Iterable[int], agents: Iterable[Agent]) -> str:
    return repr((sorted(steps), [x.to_json() for x in agents]))


def _once(find, over: tuple[Statement, ...], *more, also: str = ""):
    """``find(over, *more)``, found once per chain and ``also``."""
    if (key := (find.__name__, also, rows_key(over))) not in _known:
        if len(_known) > 512:
            _known.clear()
        _known[key] = find(over, *more)
    return _known[key]


def _found_feeds(over: tuple[Statement, ...], steps: set[int], takes: list[Agent]) -> tuple:
    """What :func:`given_back` and :func:`feeders` say of a chain ``over``, its rows read as one
    (:func:`_chained`)."""
    from .constraints import _subject
    from .mechanisms import _bound_both, _compatible, _feeds, _given, _one

    every, back = range(len(over)), ways_back(over, steps, takes)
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

    def feed(j: int, k: int) -> dict[int, str]:
        """What row ``j`` feeds row ``k`` (:func:`mechanisms._feeds`), or ``k`` carries on, by its
        place in ``takes``. A way back feeds no row it turns back (:func:`ways_back`)."""
        return {} if k in back.get(j, ()) else {
            at: _n(t.name) for at, t in enumerate(takes[k]) if any(
                _feeds([(m, c)], t) or _one(m, t) and carries(j, k, m, c) for m, c in given[j])}

    feeds = {(j, k): feed(j, k) for j, k in permutations(every, 2)}

    sides = [taken_and_made(s) for s in over]
    leads = {j: {k for k in every if feeds.get((j, k))} for j in every}  # to, by any others
    while any((more := {j: {i for k in on for i in leads[k]} - on
                        for j, on in leads.items()}).values()):
        leads = {j: on | more[j] for j, on in leads.items()}

    def carried(j: int, k: int) -> set[str]:
        """What row ``j`` gives back to row ``k`` leading to it, a catalyst of theirs, in a form
        ``k`` takes; ``j`` not its way back."""
        if j not in leads[k] or k in back.get(j, ()):
            return set()
        if len(sides[k][0]) < 2 or sum(e > 0 for _, e in sides[j][1]) < 2:
            return set()
        return {_n(x.name) for x, e in sides[j][1] if e > 0 and any(
            _compatible(x, t, set()) for t in sides[k][0] if t.name == x.name)}

    returned = {(j, k): names for j, k in permutations(every, 2) if (names := carried(j, k))}
    return returned, feeds


class Reactions:
    """The reactions a chain's rows run, expanded by BioNetGen: what each takes and changes of each
    species, and what they add up to."""

    def __init__(self, over: tuple[Statement, ...], rows: list[str], scheme=None):
        from .mechanisms import _CONTROL, named_agents

        #: How many rows it has; past them, the scheme's own rule.
        self.n = len(over)
        self.prefix = JOIN.join(rows)
        self.controls = {i for i, s in enumerate(over) if isinstance(s, _CONTROL)}
        self.model, self.emissions = _built(over, rows)
        self.rows = [{_n(a.name) for a in named_agents(s)} for s in over]
        row_of = {r: i for i, e in enumerate(self.emissions) for r in e.rules}
        # What a row frees by using up what it was bound to, a scheme may use up too.
        for rule in [r for r in self.model.rules if r.delete_molecules and scheme is not None]:
            self.model.add_component(whole := pysb.Rule(
                f"whole__{rule.name}", RuleExpression(rule.reactant_pattern, rule.product_pattern,
                                                      rule.is_reversible),
                rule.rate_forward, rule.rate_reverse, _export=False))
            row_of[whole.name] = row_of[rule.name]
        schemes = [scheme(self.model)] if scheme is not None else []
        row_of |= dict.fromkeys(schemes, self.n)
        self.bonds = _bonds(self.model, over)
        #: Whether its rows make too many forms to expand (:data:`_MOST_EXPANDED`).
        self.large = not self._expand(schemes)
        if not self.large:
            self._react(row_of)

    def refuse_large(self) -> None:
        raise MechanismError(
            f"binding {self.prefix!r}: its rows make more forms, or ways through them, than a "
            "binding follows: bind some apart")

    def turns(self, rows: Iterable[int], low: np.ndarray, high: np.ndarray, must: int | None = None,
              of: np.ndarray | None = None, spends: np.ndarray | None = None,
              net: np.ndarray | None = None,
              ) -> np.ndarray | None:
        """How often each reaction of ``rows`` turns for them to change each species, but for a
        multiple of the change ``of``, by ``low`` to ``high``, any other as little as they can and
        in the fewest turns, row ``must`` (else any) turning; on what is there with ``spends``: a
        catalyst used up, some of what that row makes of these species left. ``None`` where they
        cannot. ``net``, what each changes, if of other than species."""
        use = np.nonzero(np.isin(self.row, [*rows]) & self.on)[0]
        needs = [(self.row[use] == must) if must is not None else np.ones(len(use))]
        change = (self.net if net is None else net)[use].T if spends is None else (
            self.spent[use].T)
        if spends is not None and (gains := spends & (
                self.net[(self.row == must) & self.on] > 0).any(0)).any():
            needs.append(gains @ change)
        if of is not None:
            change = np.column_stack([change, -of])
            needs = [np.append(needs[0], 0), np.append(0 * needs[0], 1)]
        if not np.any(needs, 1).all():
            return None
        # What no bound holds, held to a change of its own, which costs more than turns do.
        off = np.eye(len(low))[:, np.isinf(low) & np.isinf(high)]
        change = np.hstack([change, off, -off])
        needs = [np.append(need, np.zeros(2 * off.shape[1])) for need in needs]
        low, high = (np.where(np.isinf(low) & np.isinf(high), 0, x) for x in (low, high))
        same = low == high
        below, above = np.isfinite(high) & ~same, np.isfinite(low) & ~same
        got = linprog(np.append(np.ones(change.shape[1] - 2 * off.shape[1]),
                                np.full(2 * off.shape[1], 100)), method="highs",
                      A_eq=change[same] if same.any() else None,
                      b_eq=low[same] if same.any() else None,
                      A_ub=np.vstack([change[below], -change[above], -np.array(needs, float)]),
                      b_ub=np.concatenate([high[below], -low[above], -np.ones(len(needs))]))
        if got.status:
            return None
        out = np.zeros(len(self.net))
        out[use] = np.where((x := got.x[:len(use)]) > _NONE, x, 0)
        return out

    def ways_back(self, taken: np.ndarray, steps: set[int]) -> dict[int, set[int]]:
        """The rows turning others back, and which: with these it, and each of them but the
        reaction's ``steps``, leaves all it changes as it was (:meth:`_undone`; a phosphatase, its
        kinase), as they do not without it, but for what it spends that no other row makes, or
        gives off that none takes, where that leaves it something it takes and makes (`A is
        degraded` only uses up the A of `J increases A`); nor all between them just what some of
        them do alone (S binding T, beside `S -> P`, which frees it again). None that a step the
        others turn back needs to turn (:meth:`needed`, the reaction taking ``taken``), nor, where
        they turn back none, any step, nor, going round nothing these need, any row beside them; of
        rows none needs, none joining molecules, which the rest take apart."""
        out: dict[int, set[int]] = {}
        every = {*range(self.n)}
        ways = {k: self.needed(taken, k, steps) for k in every}
        asked = steps.union(*(ways[k] for k in steps))
        joins = {*self.row[self._joins()].tolist()}

        def kept(i: int, change: np.ndarray) -> np.ndarray:
            """Of row ``i``'s ``change``, but what it spends and no other row makes, or gives off
            and none takes (water, phosphate)."""
            beside = self.net[(self.row != i) & self.on]
            return change * np.where(change > 0, (beside < 0).any(0), (beside > 0).any(0))

        # Of each row beside the steps, what leads on from another and to one.
        changes = {i: [(c, of) for c in np.unique(self.net[(self.row == i) & self.on], axis=0)
                       if all((of * way > 0).any() == (c * way > 0).any() for way in (1, -1)
                              for of in [kept(i, c)]) for of in [kept(i, c)]]
                   for i in every - steps}
        holds = {i: np.any([of for _, of in cs], 0) for i, cs in changes.items() if cs}
        for j, whole, change in ((j, *c) for j in sorted(holds) for c in changes[j]):
            for others in _least((steps | holds.keys()) - {j},
                                 lambda rows: self._undone(change, rows) is not None):
                ring, left = others | {j}, self._undone(change, others) + whole - change
                lost = abs(left) > _NONE
                if any(lost[holds[i]].any() for i in ring - steps) or lost.any() and any(
                        self.turns(ring - {i}, left, left) is not None for i in ring):
                    continue
                need = steps if ring & steps else asked if ring & asked else asked.union(
                    *(ways[k] for k in every - ring))
                for i in ring - need:
                    if ring & need or i not in joins or ring <= joins:
                        out.setdefault(i, set()).update(ring & need or ring - {i})
        return out

    def ending(self, steps: set[int]) -> set[int]:
        """The ``steps`` making something no other of them takes, or that lose a molecule."""
        made, taken = ({k: (self.net[(self.row == k) & self.on] * sign > 0).any(0)
                        for k in steps} for sign in (1, -1))
        loses = {*self.row[self.on & self._lost().any(1)].tolist()}
        return {k for k in steps if k in loses or (made[k] & ~np.any(
            [taken[j] for j in steps - {k}] or [0 * made[k]], 0)).any()} or steps

    def _lost(self) -> np.ndarray:
        """Which molecules, by name, each reaction uses up, making none of any."""
        names = sorted({m[0] for x in self.species for m in x})
        net = self.net @ np.array([[sum(m[0] == n for m in x) for n in names]
                                   for x in self.species], float)
        return (net < 0) & (net <= 0).all(1)[:, None]

    def _undone(self, change: np.ndarray, rows: Iterable[int]) -> np.ndarray | None:
        """What ``rows``, or some of them, leave of ``change``, undoing it: all it changes as it
        was, what it makes led round to what it takes; ``None`` where they do not."""
        touched, inf = change != 0, np.inf
        turns = self.turns(rows, np.where(touched, 0, -inf), np.where(touched, 0, inf), of=-change)
        if turns is None:
            return None
        if not self._leads(turns, change > 0, change < 0):
            return next((got for k in {*self.row[turns > 0].tolist()} if (
                got := self._undone(change, {*rows} - {k})) is not None), None)
        back = turns @ self.net
        return change + back * abs(change).max() / abs(back[touched]).max()

    def add_up(self, scheme: str, over: tuple[Statement, ...], rows: list[str],
               takes: list[Agent]) -> tuple[set[int], set[int], set[str]]:
        """The rows whose reactions the scheme's reaction, ``scheme`` as it is written, taking
        ``takes``, is the sum of: the least sets of them that are, each one flux mode; those
        another way through it (:meth:`_sources`); and the molecules going round them. Refused: a
        scheme that is no such sum, or two of them run apart, or that also turns a form its rows
        leave as it is (S{pS1} of `S -> P`, for `S{-pS1} -> P`, no row beside turning S1);
        one leaving out a row that makes what it takes, of nothing the reaction gives; one a row
        beside takes back at a cost, and one beside a row making some of what it makes another way
        (:meth:`_sources`). None of a binding, which may always drive it instead."""
        from .mechanisms import _agent_said, _as_agents, _said_reaction

        at = np.nonzero(self.row == self.n)[0]
        zero, every = np.zeros(self.net.shape[1]), range(self.n)
        head = f"binding {JOIN.join(rows)!r}: its scheme's reaction, `{scheme}`, "

        def said(change: np.ndarray) -> str:
            return _said_reaction(over, *([(self.model.species[x], abs(n)) for x, n in enumerate(
                change) if n * sign > _NONE] for sign in (-1, 1)))

        def named(some: Iterable[int]) -> str:
            return " and ".join(repr(rows[j]) for j in sorted(some))

        def sum_(some: Iterable[int], i: int, but: Iterable[int] = ()) -> np.ndarray | None:
            """How often the rows ``some`` turn, not the reactions ``but``, to add up to ``i``."""
            on = np.nonzero(np.isin(self.row, [*some]) & (self.on | self.whole))[0]
            on = on[~np.isin(on, [*but])]
            got = linprog(np.ones(len(on)), A_eq=self.net[on].T, b_eq=self.net[i],
                          method="highs-ds") if len(on) else None
            if got is None or got.status:
                return None
            out = np.zeros(len(self.net))
            out[on] = np.where(got.x > _NONE, got.x, 0)
            return out

        def mode(some: Iterable[int], i: int) -> np.ndarray | None:
            """As :func:`sum_`, as one flux mode."""
            first = sum_(some, i)
            return next((x for x in (first, *(sum_(some, i, [r]) for r in np.nonzero(first)[0]))
                         if x is not None and self._one(x)), None)

        flows = {i: [x for some in _least(every, lambda some, i=i: sum_(some, i) is not None)
                     if (x := mode(some, i)) is not None] for i in at if self.net[i].any()}
        sums = {i: [{*self.row[x > 0].tolist()} for x in of] for i, of in flows.items()}
        if not any(sums.values()):
            for i in sums:
                if (x := self.turns(every, zero, zero, of=self.net[i])) is not None:
                    parts = dict.fromkeys(said(part) for r in np.nonzero(x)[0] if (
                        abs(part := self._part(x, r)) > _NONE).any())
                    raise MechanismError(
                        head + "is two its rows run apart: write one of `"
                        + "` and `".join(parts) + "`")
            near = self._nearest([*sums])
            near = said(near) if near is not None and (abs(near) > _NONE).any() else None
            raise MechanismError(
                head + ("changes nothing its rows take" if not sums else
                        "is not its rows' reactions added up" + (
                            f": the nearest they come is `{near}`" if near else "")))
        # On a form its rows turn into one it runs on, it is these and then the other's.
        least = [some for of in sums.values() for some in of]
        flows = {i: kept for i, of in flows.items() if (kept := [x for x, some in zip(
            of, sums[i]) if not any(other < some for other in least)])}
        turned_by = [{x for r in e.rules for x in _turns(self.model.rules[r])}
                     for e in self.emissions]
        # A control row, only where the scheme itself turns what it turns.
        steps = {j for of in flows.values() for x in of for j in self.row[x > 0].tolist()
                 if j not in self.controls or turned_by[j] & _turns(self.model.rules[-1])}
        beside, bound = {*every} - steps, self._binding()
        elsewhere = {x for k in beside for x in turned_by[k]}
        for i in (i for i, of in sums.items() if not of):
            if not any(self._alike(i, j, lambda site: site not in elsewhere) for j in flows):
                raise MechanismError(
                    head + f"also turns `{said(self.net[i])}`, which its rows' reactions do not "
                    "add up to: write the states they take, `" + " + ".join(
                        _agent_said(a) for a in _as_agents(over, [self.model.species[x] for x in
                            self.model.reactions[next(iter(flows))]["reactants"]])) + "`")
        whole = {x for i in flows for x in np.nonzero(self.net[i])[0]}
        seen = self.net @ (written := self._as_written())
        # Each reaction of a row beside, on what is there or the rows make.
        start = self.present((self.net[[*flows]] < 0).any(0))
        there = self._grown(start, self.on)
        turned = ~(self.takes[:, ~there] > 0).any(1) & self.on
        also, others = set(), []
        for i in flows if len(self.species) <= _MOST_SPECIES else ():
            through, more = self._sources(seen[i], seen, turned, steps, (written[start] > 0).any(0))
            also |= through & beside
            others += more
        for back, of, change in others:
            if back and not of <= bound:
                raise MechanismError(
                    head + f"is taken back by row {named(of)}, `{said(change)}`, which changes "
                    "more than it does: no rate of its would show that. Bind them apart")
        self._refuse_fed(head, over, rows, [*flows], start, written, beside - bound)
        for back, of, change in others:
            if not back and of & beside - self.controls - bound:
                way = f", `{said(change)}`" * bool((abs(change) > _NONE).any())
                raise MechanismError(
                    head + f"does some of what, by row {named(of)}, its rows do another way{way}: "
                    "one rate is not both. Bind the rows apart")
        round_ = set().union(*(np.nonzero(self._round(t))[0] for of in flows.values() for t in of))
        named = {mp.monomer.name for cp in self.model.rules[-1].reactant_pattern.complex_patterns
                 for mp in cp.monomer_patterns}  # not a partner let go
        going = {m[0] for x in round_ for m in self.species[x]} - named.intersection(
            m[0] for x in whole for m in self.species[x])
        return steps, also, going

    def _refuse_fed(self, head: str, over: tuple[Statement, ...], rows: list[str], at: list[int],
                    start: np.ndarray, written: np.ndarray, beside: set[int]) -> None:
        """Refuse a scheme, its reactions ``at``, that leaves out a row making what it takes, of
        what is there at the ``start`` and nothing it makes, or that its own leads to."""
        from .mechanisms import _agent_said, _bound_both
        from .schemes import taken_roles

        took, made = ((self.net[at] * way > 0).any(0) for way in (-1, 1))
        takes = (self.net[self.on] < 0).any(0)
        low = np.where(start & ~self._from_these(took | made, self.net[self.on]), -np.inf, 0)
        high = np.append(np.where(took | made | ~takes, np.inf, 0), [np.inf, 0])
        undoes, took = (self.net[:, made] < 0).any(1), took & ~made
        every, joins = {*range(self.n)} - self.controls, self._binding()
        for of, but in product(  # each molecule, as it writes it
                [of for of in written.T > 0 if (took & of).any()], (joins, set())):
            new = self.net[:, took & of].sum(1)
            turns = self.turns(every - but, np.append(np.where(took & ~of, -np.inf, low), [1, 0]),
                               high, net=np.column_stack([self.net, new, undoes]))
            if turns is None or not beside & {*self.row[turns > 0]} or not made.any() and not (
                    turns @ self.net < -_NONE).any():
                continue
            x = max(np.nonzero(turns)[0], key=lambda x: (self.row[x] in beside, new[x]))
            j, makes = int(self.row[x]), self.net[x] > 0
            some = made_ if (made_ := makes & took).any() else makes
            names = {m[0] for y in np.nonzero(some)[0] for m in self.species[y]}
            taken = " + ".join(_agent_said(a) for a, e in _bound_both(over[j])[1]
                               if e > 0 and _n(a.name) in names)
            by = [f"`{role}`" for _, role in taken_roles(over, j)]
            raise MechanismError(
                head + f"takes `{taken}`, which row {rows[j]!r} makes: write that row a step of "
                f"it, taking what it takes{', ' * bool(by)}{' and '.join(by)}")

    def _nearest(self, at: list[int]) -> np.ndarray | None:
        """What the rows' reactions change, one flux mode of them, that is nearest to one of the
        reactions ``at``, leaving least of what one row makes and another takes."""
        use = np.nonzero((self.row < self.n) & (self.on | self.whole))[0]
        n, got = self.net.shape[1], []
        apart = np.tile(1 + 0.1 * ((self.net[use] > 0).any(0) & (self.net[use] < 0).any(0)), 2)
        for i in at:
            off = np.eye(n)
            x = linprog(np.concatenate([np.full(len(use), 1e-3), apart]), method="highs",
                        A_eq=np.hstack([self.net[use].T, off, -off]), b_eq=self.net[i],
                        A_ub=-np.append(np.ones(len(use)), np.zeros(2 * n))[None],
                        b_ub=[-1], integrality=1)
            if not x.status:
                turns = np.zeros(len(self.net))
                turns[use] = x.x[:len(use)].round()
                got += [(abs(self.net[i] - part) @ apart[:n], *part) for r in np.nonzero(turns)[0]
                        for part in [self._part(turns, r)]]
        return np.array(min(got)[1:]) if got else None

    def _one(self, turns: np.ndarray) -> bool:
        """Whether only all of ``turns`` leave alike what they do between them: they are one
        elementary flux mode."""
        net = self.net[on := np.nonzero(turns)[0]]
        within = net[:, abs(turns[on] @ net) <= _NONE]
        return len(on) - np.linalg.matrix_rank(within) == 1

    def _part(self, turns: np.ndarray, r: int) -> np.ndarray:
        """What reaction ``r`` does with the fewest of ``turns`` that leave alike all that these do
        between them."""
        net = self.net[on := np.nonzero(turns)[0]]
        within = net[:, abs(turns[on] @ net) <= _NONE]
        got = linprog(np.ones(len(on)), A_eq=within.T, b_eq=np.zeros(within.shape[1]),
                      A_ub=-1.0 * (on == r)[None], b_ub=[-1], method="highs", integrality=1)
        return got.x @ net

    def _as_written(self) -> np.ndarray:
        """What each species is as the scheme's rule writes it: how many of each molecule, in the
        states and bonds it writes of one, those bound to each other as one; all of any it does
        not."""
        rule = self.model.rules[-1]
        written: dict[str, set[str]] = {}
        for mp in (mp for side in (rule.reactant_pattern, rule.product_pattern)
                   for cp in side.complex_patterns if cp is not None for mp in cp.monomer_patterns):
            written.setdefault(mp.monomer.name, set()).update(mp.site_conditions)
        kinds: dict[tuple, int] = {}
        out = np.zeros((len(self.species), sum(map(len, self.species))))
        for x, species in enumerate(self.species):
            as_ = [(name, frozenset((site, *map(repr, value)) for site, value in sites.items()
                                    if site in written.get(name, sites)))
                   for name, _, sites in species]
            for of in [frozenset(Counter(m for m in as_ if m[0] in written).items()), *(
                    m for m in as_ if m[0] not in written)]:
                if of:
                    out[x, kinds.setdefault(of, len(kinds))] += 1
        return out[:, :len(kinds)]

    def _modes(self, net: np.ndarray, between: np.ndarray) -> np.ndarray:
        """How often each of the reactions ``net`` turns in each of their elementary flux modes, all
        ``between`` them balanced: of those balancing one more of it each time, the ones with no
        part another is."""
        modes = np.eye(len(net))
        for made in net[:, between].T:
            by = modes @ made
            up, down = by > _NONE, by < -_NONE
            if up.sum() * down.sum() > _MOST_PAIRS:
                self.refuse_large()
            mixed = (-by[down][None, :, None] * modes[up][:, None]
                     + by[up][:, None, None] * modes[down][None]).reshape(-1, len(net))
            modes = np.vstack([modes[~up & ~down], mixed])
            on = np.unique(modes > 0, axis=0, return_index=True)[1]
            modes = modes[on]
            some = (modes > 0).astype(np.float32)
            within = some @ (1 - some).T == 0
            modes = modes[within.sum(0) == 1]
            modes /= modes.max(1, keepdims=True, initial=_NONE)
        return modes

    def _sources(self, whole: np.ndarray, net: np.ndarray, turned: np.ndarray, steps: set[int],
                 start: np.ndarray) -> tuple[set[int], list[tuple[bool, set[int], np.ndarray]]]:
        """What the reactions that ``turned`` do beside the reaction (``whole``, of what each
        changes, ``net``), by their flux modes, all that goes between the rows balanced, but for
        what they draw of what is there at the ``start`` and none of the reaction's own leads to:
        the rows that are another way through it, beside its ``steps``; and the other reactions that
        no rate of it could show, whether each takes it back, and by which rows. One that does is of
        no step and changes anything else (HK1's `GLC + ATP -> G6P + ADP` beside `G6P -> GLC`) or,
        losing no molecule, it in other amounts (`P + P -> S` beside `S -> P`); any other
        makes some of what it makes, or, it making nothing, uses up what its last steps take (IDH2's
        with NNT's beside IDH3's; HK1's beside HK2's `GLC -> G6P`), but sharing a part of it, a
        conversion of its own as the rest is, beside one more (LYN's ATP to ADP, before SYK's) or
        beside a step turned back."""
        has, gains = whole != 0, whole > 0
        use = np.nonzero(turned & (self.row < self.n) & net.any(1))[0]
        net, at = np.unique(net[use], axis=0, return_inverse=True)
        of = [use[at == x] for x in range(len(net))]
        step, last, loses = (np.array([on[x].any() for x in of]) for on in (
            np.isin(self.row, [*steps]), np.isin(self.row, [*self.ending(steps)]),
            self._lost().any(1)))
        between = (net > 0).any(0) & (net < 0).any(0) & ~has
        start = np.eye(len(whole))[between & start & ~self._from_these(has, net)]

        def alike(c: np.ndarray) -> bool:
            return np.ptp(by := c[has] / whole[has]) < _NONE and by[0] > _NONE and (
                (whole < 0).any() or not (c < -_NONE).any()) and (
                gains.any() or not (c > _NONE).any())  # but nothing made or lost of something

        def both(c: np.ndarray) -> bool:
            return (c > _NONE).any() and (c < -_NONE).any()

        def to(on: np.ndarray, ends: np.ndarray) -> set[int]:
            """The reactions ``on`` that lead to the species ``ends``."""
            while (more := ends | (net[on][(net[on][:, ends] > 0).any(1)] < 0).any(0)
                   ).sum() > ends.sum():
                ends = more
            return {*on[(net[on][:, ends] > 0).any(1)].tolist()}

        def rows(some: Iterable[int]) -> set[int]:
            return {int(j) for x in some for j in self.row[of[x]]}

        as_, through, found = set(), set(), []
        for mode in self._modes(np.vstack([net, start]), between):
            c, on = (mode := mode[:len(net)]) @ net, np.nonzero(mode > _NONE)[0]
            if not c.any() and (net[on] < 0).any(1).all():
                continue  # a loop
            if alike(c):
                as_ |= rows(on)
                through |= set() if step[on].any() else rows(on)
                continue
            part, spent = has & (abs(c) > _NONE), (c[gains] < -_NONE).any()
            gives = (c[whole < 0] > _NONE).any()
            if gives and spent and not step[on].any() and (
                    c[~has].any() or np.ptp(c[part] / whole[part]) > _NONE and not loses[on].any()):
                found.append((True, {*on.tolist()}, mode))
            if gives or gains.any() and not (
                    (c < -_NONE).any() and (c[gains] > _NONE).any()) or both(c[part]) and np.ptp(
                    c[part] / whole[part]) < _NONE and both(whole[has & ~part]) and (
                    both(c[~has]) or step[on].any()):
                continue
            found.append((False, to(on, gains if gains.any() else between & (
                net[on][last[on]] < 0).any(0)), mode))
        return through, [(back, rows(some) - (set() if back else as_), sum(
            mode[x] * self.net[of[x][0]] for x in np.nonzero(mode > _NONE)[0])
            / min(mode[mode > _NONE])) for back, some, mode in found]

    def _round(self, turns: np.ndarray) -> np.ndarray:
        """The species the reactions that turn lead back to themselves."""
        net = self.net[turns > 0]
        leads = (net < 0).T.astype(int) @ (net > 0) > 0
        for _ in range(int(np.ceil(np.log2(max(2, len(leads))))) + 1):
            leads |= leads.astype(int) @ leads > 0
        return leads.diagonal()

    def _alike(self, i: int, j: int, tells: Callable[[tuple[str, str]], bool]) -> bool:
        """Whether reaction ``i`` changes each molecule, in the states and bonds that ``tells``, as
        ``j`` does, but for what more it uses up, bound to what they take."""
        def change(r: int) -> Counter:
            out = Counter()
            for x in np.nonzero(self.net[r])[0]:
                for name, _, sites in self.species[x]:
                    out[name, frozenset((site, state, bond is not None) for site, (state, bond)
                                        in sites.items() if tells((name, site)))] += self.net[r, x]
            return out

        mine, its = change(i), change(j)
        return all(mine[x] <= its[x] for x in {*mine, *its})

    def _joins(self) -> np.ndarray:
        """Which reactions join molecules into fewer."""
        made, taken = (np.maximum(net, 0).sum(1) for net in (self.net, -self.net))
        return (taken > made) & (made > 0) & self.on

    def _binding(self) -> set[int]:
        """The rows that only bind molecules together, however written (`EGF binds EGFR`, `EGF +
        EGFR -> EGFR{!EGF}`)."""
        names = sorted({m[0] for x in self.species for m in x})
        kept = ~(self.net @ np.array([[sum(m[0] == n for m in x) for n in names]
                                      for x in self.species])).any(1)
        joins = self._joins() & kept
        return {j for j in range(self.n) if joins[(self.row == j) & self.on].all()}

    def _leads(self, turns: np.ndarray, start: np.ndarray, to: np.ndarray) -> bool:
        """Whether the reactions that turn lead from the species ``start`` to each of ``to``, either
        none where nothing is made or taken."""
        net = self.net[turns > 0]
        net = np.column_stack([net, (net < 0).any(1) * 1 - (net > 0).any(1) * 1])
        start, to = (np.append(x, not x.any()) for x in (start, to))
        return bool(self._from_these(start, net)[to].all())

    @staticmethod
    def _from_these(start: np.ndarray, net: np.ndarray) -> np.ndarray:
        """The species ``start``, and all that the changes ``net`` lead to from them."""
        while (more := start | (net[(net[:, start] < 0).any(1)] > 0).any(0)).sum() > start.sum():
            start = more
        return start

    def _forms(self, x: Agent) -> list[int]:
        """The species that are ``x``: bound to nothing it does not write, where any is."""
        every = np.nonzero(self._held_as(x))[0].tolist()
        return [i for i in every if len(self.species[i]) == 1] or every

    def forms(self, x: Agent, k: int | None = None) -> set:
        """The species that are ``x``, of those row ``k`` takes where it takes any; of a chain too
        large to expand, its name."""
        if self.large:
            return {x.name}
        some = {*self._forms(x)}
        return {i for i in some if k is not None and self.takes[self.row == k, i].any()} or some

    def becomes(self, x: Agent) -> set:
        """The species that are ``x``, or made of one using it up."""
        some = self.forms(x)
        while not self.large and (more := {*np.nonzero((self.net[self.on & (
                self.net[:, [*some]] < 0).any(1)] > 0).any(0))[0].tolist()} - some):
            some |= more
        return some

    def _held_as(self, x: Agent) -> np.ndarray:
        """How often each species holds ``x``, its partners in the states it writes them in."""
        from .mechanisms import agent_pattern

        return self._holding(pysb.ComplexPattern(agent_pattern(self.model, x), None))

    def taken(self, takes: Iterable[Agent]) -> np.ndarray:
        """Which species are one of ``takes``, what the reaction takes."""
        return np.isin(np.arange(len(self.species)), [i for x in takes for i in self._forms(x)])

    def needed(self, taken: np.ndarray, k: int, steps: set[int]) -> set[int]:
        """The rows beside the ``steps``, which turn with it, row ``k`` needs to turn: those of the
        least sets that turn it, of rows and of what is there before any turns (:meth:`present`)
        though one makes it, but a row joining molecules or row ``k`` itself; what none makes is
        there for all. Of these, the ones on the most of what the reaction takes (``taken``; PIP2 of
        PLC's, not PIP3, which PTEN makes it of; ATP of HK's, not what PKM makes it of)."""
        n, made = self.n, (self.net[self.on] > 0).any(0)
        there = taken | self.present(taken) & ~(
            self.net[self._joins() | (self.row == k) & self.on] > 0).any(0)
        inf = np.full(len(there), np.inf)

        def able(some: frozenset[int]) -> bool:
            low = np.where(there & ~made, -np.inf, 0)
            low[[x - n for x in some if x >= n]] = -np.inf
            return self.turns({x for x in some if x < n} | steps | {k}, low, inf, k,
                              spends=~taken) is not None

        ways = _least({*range(n), *(n + np.nonzero(there & made)[0]).tolist()} - steps - {k}, able)
        given = {n + x for x in np.nonzero(taken)[0]}
        ways = [some for some in ways if not any(some & given < more & given for more in ways)]
        return {x for some in ways for x in some if x < n}

    def present(self, first: np.ndarray) -> np.ndarray:
        """The species there before any row turns: ``first``, of the reaction; what a row takes that
        none makes, in any state it leaves out, its smallest species where none adds to it; and,
        where these and all made of them leave a row nothing it would use up, what it takes,
        followed back through the rows making it to what none makes (ERK{pT185, -pY187} of the
        ERK{pT185, pY187} MEK makes); all of it, round a loop."""
        net, takes = self.net[self.on], self.takes[self.on]
        made, size = (net > 0).any(0), np.array([len(x) or np.inf for x in self.species])
        there = np.zeros(len(self.species), bool)
        there[:len(first)] = first
        needs = []
        for w, way in enumerate(self.held):
            used = (self.net[(self.way == w) & self.on] < 0).any(0)
            for slot, held in enumerate(way):
                x = held > 0
                x = x & used if slot not in self.kept[w] and (x & used).any() else x
                needs += [x if (net @ held > 0).any() else x & (size == size[x].min())
                          ] if x.any() else []
        while left := [x for x in needs if not (x & self._grown(there, self.on)).any()]:
            if unmade := [x for x in left if not (x & made).any()]:
                there = there | np.any(unmade, 0)
                continue
            back = np.any(left, 0) & made
            while (more := back | (takes[(net[:, back] > 0).any(1)] > 0).any(0)
                   ).sum() > back.sum():
                back = more
            there = there | (new if (new := back & ~made & ~there).any() else back)
        return there

    def _grown(self, there: np.ndarray, turning: np.ndarray) -> np.ndarray:
        """The species ``there``, and all that the reactions ``turning`` make of them."""
        while (more := there | (self.net[turning & ~(self.takes[:, ~there] > 0).any(1)] > 0
                                ).any(0)).sum() > there.sum():
            there = more
        return there

    def _expand(self, schemes: list[str]) -> bool:
        """The species the rows make of each molecule free, and of each complex they take and
        none of them binds, in every mix of the states they write its molecules in and those they
        start in, or it may be in where the rule of ``schemes`` takes it and leaves them out;
        whether they are few enough to follow."""
        from .problem_sbml import _expand
        from .regulation import _concrete

        model, bonds = self.model, self.bonds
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
        # Any a row takes a molecule in and the scheme leaves out may be another there, or bound.
        for mp in (mp for name in schemes for cp in model.rules[name].reactant_pattern
                   .complex_patterns for mp in cp.monomer_patterns):
            name = mp.monomer.name
            for site in {s for rule in model.rules for cp in rule.reactant_pattern.complex_patterns
                         for x in cp.monomer_patterns if x.monomer.name == name
                         for s in x.site_conditions} - mp.site_conditions.keys():
                states[name].get(site, set()).update(mp.monomer.site_states.get(site, ()))
                taken += [mp.monomer(**{site: 1}) % model.monomers[other](**{at: 1})
                          for other, at in bonds.get((name, site), ()) if (name, site) not in made]
        if sum(prod(map(len, sites.values())) for sites in states.values()) > _MOST_EXPANDED:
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
        new = [*(pysb.as_complex_pattern(model.monomers[name]()) for name in states), *taken]
        while new:
            had = len(seeds)
            for cp in (x for cp in new for x in mixed(cp)):
                if (x := _concrete(model, cp, bonds)) is None or any(
                        x.is_equivalent_to(y) for y in seeds):
                    continue
                seeds.append(x)
                model.add_component(
                    one := pysb.Parameter(f"seed__{len(seeds)}", 1.0, _export=False))
                model.add_initial(pysb.Initial(x, one, _export=False))
            if len(seeds) == had:
                break
            # No complex grows past what the rows write: a dimer where one does, of what it binds.
            most = max(Counter(mp.monomer.name for mp in cp.monomer_patterns).most_common(1)[0][1]
                       for cp in (*seeds, *(cp for rule in model.rules for side in (
                           rule.reactant_pattern, rule.product_pattern)
                           for cp in side.complex_patterns if cp is not None)))
            model.reset_equations()
            _expand(model, dict.fromkeys((m.name for m in model.monomers), most))
            self.species = [molecules(pysb.as_complex_pattern(x)) for x in model.species]
            if len(self.species) > _MOST_EXPANDED:
                return False
            new = [cp for rule in model.rules for cp in rule.reactant_pattern.complex_patterns
                   if cp is not None and not self._holding(cp).any()]
        return True

    def _react(self, row_of: dict[str, int]) -> None:
        """Each reaction: what it takes (``takes``) and changes (``net``) of each species; its
        rule's way (``way``) and row (``row``); whether it is the row's own, not a binding letting
        go (``on``), or uses up what that would free (``whole``); and in how many ways it turns
        (``scale``: a dimer acts as each of its two would alone, and two that differ meet either
        way round). Of each way, how often each species holds each complex it takes (``held``),
        which of these it leaves as they are, its catalysts (``kept``), and which each species is
        taken as (``slots``)."""
        model, n = self.model, len(self.species)
        if not model.reactions:
            raise MechanismError(f"binding {self.prefix!r}: none of its rows changes anything")
        order = {rule.name: i for i, rule in enumerate(model.rules)}  # not BioNetGen's listing's
        ways = {way: i for i, way in enumerate(sorted(
            {(r["rule"][0], r["reverse"][0]) for r in model.reactions},
            key=lambda way: (order[way[0]], way[1])))}
        self.net = np.zeros((len(model.reactions), n))
        self.way = np.array([ways[r["rule"][0], r["reverse"][0]] for r in model.reactions], int)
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
            each = _orders(self.held[self.way[i]], r["reactants"])
            each = {xs: times for xs, times in each.items() if all(  # its catalyst it leaves
                self.net[i, xs[n]] >= 0 for n in self.kept[self.way[i]])} or each
            for xs, times in each.items():
                self.slots[i, range(len(xs)), xs] += times / sum(each.values())
        for (_, *xs), on in alike.items():
            self.scale[on] *= sum(_orders(self.held[self.way[on[0]]], xs).values()
                                  ) / self.scale[on].sum()
        self.takes = self.slots.sum(1)
        #: ``net``, a catalyst used up.
        self.spent = np.array([self.net[i] - np.isin(np.arange(n), [*{*r["reactants"]} & {
            *r["products"]}]) for i, r in enumerate(model.reactions)]).reshape(-1, n)
        names = list(ways)
        self.row = np.array([row_of[names[w][0]] for w in self.way], int)
        first = {}  # a row's rule turning back an earlier one of it is a binding letting go
        for row, way, change in zip(self.row, self.way, self.net):
            first[row, change.tobytes()] = min(way, first.get((row, change.tobytes()), way))
        lets_go = {way for row, way, change in zip(self.row, self.way, self.net)
                   if names[way][1] or way > first.get((row, (0 - change).tobytes()), way)}
        self.whole = np.array([names[way][0].startswith("whole__") for way in self.way], bool)
        self.on = np.array([way not in lets_go for way in self.way], bool) & ~self.whole

    def _holding(self, cp) -> np.ndarray:
        """How often each species holds the pattern ``cp``."""
        pattern = molecules(pysb.as_complex_pattern(cp))
        return np.array([holds(x, pattern) for x in self.species], float)


def _orders(held: list[np.ndarray], xs: Sequence[int]) -> dict[tuple[int, ...], float]:
    """Each order in which the complexes ``held`` take the species ``xs``, and in how many ways."""
    ways = {(): 1.0}
    for of in held:
        ways = {(*order, x): times * float(of[x]) for order, times in ways.items()
                for x in {*xs} if of[x] and order.count(x) < xs.count(x)}
    return ways


def _least(every: Iterable[int], able) -> list[frozenset[int]]:
    """The least sets of ``every`` that are ``able``, as any with more of them is."""
    found: list[frozenset[int]] = []
    seen: set[frozenset[int]] = set()

    def go(some: frozenset[int]) -> None:
        if some in seen:
            return
        seen.add(some)
        if (one := next((x for x in found if x <= some), None)) is None:
            if not able(some):
                return
            one = some
            for i in sorted(some, reverse=True):
                one = one - {i} if able(one - {i}) else one
            found.append(one)
        for i in sorted(one):
            go(some - {i})

    go(frozenset(every))
    return found


class Network(Reactions):
    """The reactions of a chain's rows, asked what drives the reaction they are (see the module
    docstring)."""

    def __init__(self, over: tuple[Statement, ...], rows: list[str], composed: Composed,
                 steps: frozenset[int]):
        vars(self).update(vars(reactions(over, rows)))
        self._known: dict[int, dict] = {}
        #: Whether its rows make too many forms to follow (:data:`_MOST_SPECIES`).
        self.large = self.large or len(self.species) > _MOST_SPECIES
        #: The rows that drive the reaction, or make it.
        self.leads = set(range(len(over)))
        #: What is ever there, of the start and what the rows make.
        self.there: set = {x for names in self.rows for x in names}
        if self.large:
            return
        self.species = [*self.species]
        #: The rows whose reactions add up to it, which turn with it, and these.
        self.steps, self.row = steps, self._beside(steps, composed)
        self.own = np.isin(self.row, [*steps]) & self.on
        back = ways_back(over, steps, composed.takes)
        self._aim(composed, back)
        self._cut(self.taken(composed.takes))
        self.leads = self._leading()

    def _beside(self, steps: Iterable[int], composed: Composed) -> np.ndarray:
        """The row of each reaction; one of the ``steps`` on a molecule in another state than the
        reaction takes it in and leaves it in, a row of its own beside it, ``n`` on (SHC1 with
        TAU{pS9}, of `TAU binds SHC1` and a scheme that writes TAU{-pS9} on both its sides)."""
        from .mechanisms import _bare, _molecules, _states, _with_facets

        other = np.zeros(len(self.species), bool)
        taken, made = (_molecules(xs) for xs in (
            composed.takes, [x for x, e in composed.makes if e > 0]))
        for x, y in product(taken, made):
            if x.name != y.name or any([a.name for a in of].count(x.name) > 1
                                       for of in (taken, made)):
                continue
            same = {k for k, v in _states(x).items() if _states(y).get(k) == v}
            form = _with_facets(_bare(x), x, {k for k in same if k[0] != "bond"})
            form.bound_conditions = [BoundCondition(_bare(b.agent), b.is_bound) for b in
                                     x.bound_conditions if ("bond", _n(b.agent.name)) in same]
            other |= (self._held_as(form) == 0) & [any(m[0] == _n(x.name) for m in species)
                                                   for species in self.species]
        own = np.isin(self.row, [*steps]) & self.on
        other &= ~self._from_these(self.taken(composed.takes), self.net[own])
        return self.row + self.n * (own & (self.net[:, other] < 0).any(1))

    def _leading(self) -> set[int]:
        """The rows a path leads on from to the reaction, its steps among them."""
        return {*self.steps, *(j for j in {*range(self.n)} - self.steps if any(
            self._trails(j, np.eye(len(self.net))[r]) for r in np.nonzero(
                (self.row == j) & self.on & self.live)[0]))}

    def _aim(self, composed: Composed, back: dict[int, set[int]]) -> None:
        """What is asked after (``goals``, how much each species holds of it): what the reaction
        makes, but, beside something else, what is left inactive, spent, or some of the rows make
        between them without another of these, and not that without it (ADP, of a step and its way
        back too). Making nothing, what is
        gone of what its steps take, counted as one more species, whichever row's reactions take it
        away, in a form a step takes. ``makers``, of each, the steps making it."""
        from .mechanisms import _molecules

        same = [x.to_json() for x in composed.takes]
        goals = [x for x, e in composed.makes if e > 0 and x.to_json() not in same]
        goals = [x for x in goals if all(
            a.activity is None or a.activity.is_active for a in _molecules([x]))] or goals
        self.goals = [w for x in goals if (
            w := np.sign(self._held_as(x))).any()]
        round_ = [*self.steps.union(back, *back.values())]
        ring = self.net[self.on & np.isin(self.row, round_)]
        handed = (ring > 0).any(0) & (ring < 0).any(0) & ~self.taken(composed.takes)

        def alone(w: np.ndarray, of: np.ndarray) -> bool:
            """Whether some rows make ``w`` between them and no ``of``, using up nothing that the
            steps, the ways back and what these undo hand each other."""
            low = np.append(np.where(handed, 0, -np.inf), [1, 0])
            high = np.append(np.full(len(low) - 1, np.inf), 0)
            return self.turns({*self.row}, low, high, net=np.column_stack(
                [self.net, self.net @ w, self.net @ of])) is not None

        self.goals = [w for w in self.goals if not any(
            alone(w, of) and not alone(of, w) for of in self.goals if of is not w)]
        if not self.goals:
            taken, lost = (self.takes[self.own] > 0).any(0), self._lost()
            gone = np.any([lost[:, of].all(1) for of in lost[self.own & lost.any(1)]], 0) & (
                self.net[:, taken] < 0).any(1) if (self.own & lost.any(1)).any() else self.own
            self.species.append([])
            self.net = np.column_stack([self.net, gone])
            self.takes = np.column_stack([self.takes, 0 * gone])
            self.slots = np.concatenate([self.slots, 0 * self.slots[:, :, :1]], 2)
            self.held = [[np.append(held, 0) for held in taken] for taken in self.held]
            self.goals = [np.eye(len(self.species))[-1]]
        self.makers = [of for w in self.goals
                       if (of := {*self.row[self.own & (self.net @ w > 0)].tolist()})]
        #: What each reaction makes of each, and that but for what a row takes that turns on nothing
        #: else, no step, way back or row this turns back: using it up slows nothing.
        self.makes = np.array([self.net @ w for w in self.goals])
        self.makes[:, self.row >= self.n] = np.minimum(self.makes[:, self.row >= self.n], 0)
        counts = [*round_, *self.row[self.on & ~(self.makes < 0).any(0)]]
        self.slows = np.where(np.isin(self.row, counts), self.makes, np.maximum(self.makes, 0))

    def _cut(self, taken: np.ndarray) -> None:
        """Which reactions turn (``live``): those of what the reaction takes (``taken``) and makes,
        what else is there (:meth:`present`), and all made of these, its steps' only of what comes
        of what it takes."""
        there = self._grown(self.present(taken) | np.any(self.goals, 0), self.on)
        self.there = {*np.nonzero(there)[0].tolist()}
        new = self.own & (self.net >= 0).all(1)
        its = self._from_these(taken | (self.net[new] > 0).any(0) | (not taken.any()),
                               self.net[self.on])
        self.live = ~(self.takes[:, ~there] > 0).any(1) & (
            ~self.own | new | (self.net[:, its] < 0).any(1))

    def sign(self, x: Agent, rows: set[int] | None = None) -> int | None:
        """The sign more of ``x``, in each form it stands for, drives the reaction with, ``None``
        where both; of what the reaction takes, as ``rows`` alone see more of it."""
        if self.large:
            return None
        signs = _joined(got for i in self._forms(x) for j, got in self._from(i).items()
                        if rows is None or j in rows)[1]
        return next(iter(signs)) if signs and len(signs) == 1 else None

    def stands_for(self, x: Agent) -> dict[int, set[int]]:
        """For each row ``x`` takes part in that leads to the reaction, the rows on its trails
        there, itself too."""
        if self.large:
            return {j: set(range(self.n)) for j, names in enumerate(self.rows)
                    if _n(x.name) in names}
        out: dict[int, set[int]] = {}
        for i in self._forms(x):
            for j, (rows, _) in self._from(i).items():
                out.setdefault(j, set()).update(rows)
        return out

    def _from(self, x: int) -> dict[int, tuple[set[int], frozenset[int]]]:
        """For each row more of the species ``x`` turns that leads to the reaction, its trails."""
        if x not in self._known:
            more = np.eye(len(self.species))[x]
            got: dict[int, list] = {}
            for j in sorted(set(self.row[self.live & (self.takes[:, x] > 0)])):
                got.setdefault(int(j % self.n), []).extend(
                    self._trails(j, turns, x) for turns, *_ in self._driven(j, more, more))
            self._known[x] = {j: on for j, of in got.items() if (on := _joined(of))[1] is not None}
        return self._known[x]

    def _trails(self, first: int, turned: np.ndarray, x: int | None = None
                ) -> tuple[set[int], frozenset[int]] | None:
        """The rows a change of the reactions of row ``first``, by how much each is ``turned``,
        passes on its way to the reaction, and the signs it drives the reaction with: up
        where it leaves more of what the reaction makes and less of none of it, down where less and
        more of none, but by using it up; where neither, as it turns a step faster or slower.
        ``None`` where it does not get there, or only to a step undoing it that is none of what the
        reaction makes, or making some of that and not the rest.

        A row is driven by what those before it change between them, the one before it some of that:
        what one of them only gives back drives nothing (S{-pS1}, back from a phosphatase, its
        kinase), nor, between two steps of the reaction, what both use up (the ICT and NAD of IDH3,
        and of IDH2 with NNT), as each asks for it (a kinase of PIP2 uses up no AKT{!PIP2}). A row
        turning as fast as before, but on other forms, hands a change on (a move of ERK in any
        state, after its kinase), to what the row making it does not drive itself, and tells the
        signs of what it so makes. Past steps making all the reaction makes go only its steps. What
        a catalyst makes, against what was changed before it, is more of it or less (GSK3B{-pS9},
        which AKT turns to the GSK3B{pS9} that activates it). What comes back round a loop to a
        species before, but to what the reaction makes, or to the species ``x`` more of which is
        asked after, passes the loop's rows, but tells no sign."""
        rows: set[int] = set()
        signs: set[int] = set()
        steps: set[int] = set()
        led, seen = False, set()

        def reach(on: frozenset[int], k: int, turns: np.ndarray, total: np.ndarray,
                  slows: np.ndarray, tells: bool, faster: bool = True) -> None:
            nonlocal led
            made = self.makes[:, turns != 0]
            told = {int(x) for x in np.sign(slows * (abs(slows) > _NONE))} - {0}
            if faster and (k in self.steps and (matters or (abs(total) > _NONE).any()) or told and (
                    made > 0).all(0).any()):
                led = True
                rows.update(int(j % self.n) for j in on)
            if tells and made.any():
                signs.update(told)
            if tells and faster and k in self.steps:
                steps.update(np.sign(turns[turns != 0]).astype(int).tolist())

        def go(on: frozenset[int], total: np.ndarray, new: np.ndarray, slows: np.ndarray,
               spent: np.ndarray, lately: np.ndarray, mine: np.ndarray,
               handed: np.ndarray | None, tells: bool,
               passed: frozenset[int] = frozenset()) -> None:
            key = (on, total.tobytes(), new.tobytes(), slows.tobytes(), spent.tobytes(),
                   mine.tobytes(), None if handed is None else handed.tobytes(), tells, passed)
            if key in seen:
                return
            seen.add(key)
            done = self.makers and all(of & on for of in self.makers)
            for k in (self.steps if done else {*self.row}) - on:
                back = None if x is None else (x, 0 if tells else max(total[x], 0) or min(
                    total[x] + max(-start[x], 0), 0))
                driven = self._driven(k, total, new, spent, lately, back)
                could = np.array([turns @ self.net for turns, _, _ in driven])
                for turns, faster, acts in driven:
                    if faster and handed is not None and self._drives(handed, k):
                        continue
                    if tells and acts:
                        turned_back = turns[:, None] * self.net * total < 0
                        turns = turns * ~turned_back[:, [*passed | acts]].any(1)
                    then = turns @ self.net
                    against = total * then < -_NONE
                    much = abs(total[against] / then[against]) if acts else []
                    for by_much in ((100 * max(much), *([min(much) / 100] * tells)) if len(much)
                                    else (1,)):
                        now, left = then * by_much, slows + self.slows @ turns * by_much
                        reach(on | {k}, k, turns, total + now, left, tells, faster)
                        uses = turns * self.on * (k in self.steps) * by_much
                        go(on | {k}, total + now, now, left, spent + uses, uses, could,
                           None if faster else mine if handed is None else handed, tells,
                           passed | acts - ends)

        start, slows = turned @ self.net, self.slows @ turned
        ends = {*np.nonzero(np.any(self.goals, 0))[0].tolist()}
        matters = any(abs(w @ start) > _NONE for w in self.goals)
        reach(frozenset({first}), first, turned, start, slows, True)
        uses = turned * self.on * (first in self.steps)
        for tells in (True, False):
            go(frozenset({first}), start, start, slows, uses, uses,
               self.net[(self.row == first) & self.on & self.live], None, tells)
        return (rows, frozenset(signs or steps)) if led else None

    def _driven(self, k: int, change: np.ndarray, lately: np.ndarray,
                spent: np.ndarray | None = None, spent_lately: np.ndarray | None = None,
                back: tuple[int, float] | None = None
                ) -> list[tuple[np.ndarray, bool, frozenset[int]]]:
        """How row ``k`` turns on the ``change``, ``lately`` some of it, by each complex it takes
        and what it takes beside (a catalyst, on all its row takes at once: CBL degrades EGFR in
        every state): how much more each reaction turns, using up no more than the change brings,
        whether faster or slower between them, and, of a catalyst, the species of it that changed.
        But for what both it and the steps turned (``spent``, each reaction's turns,
        ``spent_lately`` of ``lately``) use up of that complex; and with species ``back[0]`` changed
        by ``back[1]``."""
        out, own = [], (self.net[(self.row == k) & self.on] < 0).any(0) & (k in self.steps)
        its = (self.row == k) & self.live & self.on
        for w in sorted({*self.way[its]}):
            on = its & (self.way == w)
            for slot, held in enumerate(self.held[w]):
                held = held * (self.takes[on] > 0).any(0)
                total, new = change.copy(), lately
                if spent is not None and own.any():
                    takers = self.net @ held < 0
                    uses = np.minimum(self.net[takers], 0) * own
                    total -= spent[takers] @ uses
                    new = lately - spent_lately[takers] @ uses
                if back is not None:
                    new = new.copy()
                    total[back[0]] = new[back[0]] = back[1]
                if not (held * new).any():
                    continue
                faster = abs(held @ total) > _NONE and abs(held @ new) > _NONE
                beside: dict[bytes, list[tuple[int, int]]] = {}
                for i in np.nonzero(held * total)[0]:
                    for r in np.nonzero(on & (self.takes[:, i] > 0))[0]:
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
                        out.append((turns / most, faster, frozenset(np.nonzero(
                            held * total)[0].tolist() if slot in self.kept[w] else ())))
        return out

    def _drives(self, changes: np.ndarray, k: int) -> bool:
        """Whether any of ``changes`` makes row ``k`` turn faster or slower."""
        return any((abs(changes @ held) > _NONE).any()
                   for w in {self.way[r] for r in np.nonzero(self.row == k)[0]}
                   for held in self.held[w])


def _joined(trails) -> tuple[set[int], frozenset[int] | None]:
    """The rows and the signs of all the ``trails`` that lead to the reaction, none ``None``."""
    led = [on for on in trails if on is not None and on[1] is not None]
    return (set().union(*(rows for rows, _ in led)),
            frozenset().union(*(signs for _, signs in led)) if led else None)


def _bonded(side) -> set[tuple[str, str]]:
    """The sites the complexes of ``side``, a rule's or a list, write bound."""
    return {(mp.monomer.name, site) for cp in getattr(side, "complex_patterns", side)
            if cp is not None for mp in cp.monomer_patterns
            for site, value in mp.site_conditions.items() if _split(value)[1] is not None}


def _turns(rule: pysb.Rule) -> set[tuple[str, str]]:
    """The sites ``rule`` leaves in another state, or bound otherwise, than it takes them, or than
    a molecule it makes new starts in."""
    from .mechanisms import default_state

    was: dict[str, list[dict]] = {}
    for mp in (mp for cp in rule.reactant_pattern.complex_patterns for mp in cp.monomer_patterns):
        was.setdefault(mp.monomer.name, []).append(mp.site_conditions)
    out = set()
    for mp in (mp for cp in rule.product_pattern.complex_patterns if cp is not None
               for mp in cp.monomer_patterns):
        before = of.pop(0) if (of := was.get(mp.monomer.name)) else default_state(mp.monomer)
        out |= {(mp.monomer.name, site) for site, x in mp.site_conditions.items() if site in before
                and [_split(before[site])[0], _split(before[site])[1] is None] != [
                    _split(x)[0], _split(x)[1] is None]}
    return out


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


def alone(stmt: Statement, policy: str, prefix: str, library=None) -> tuple[str, ...]:
    """The rules entry ``policy`` (of ``library``, else the package's) builds for ``stmt`` alone,
    as row ``prefix``; none where it refuses it."""
    from .mechanisms import REGISTRY, _emit

    try:
        _, (emission,), *_ = _emit([(stmt, policy, prefix, None, None)], {},
                                   REGISTRY if library is None else library)
    except MechanismError:
        return ()
    return emission.rules


def _chained(over: tuple[Statement, ...]) -> tuple[Statement, ...]:
    """``over`` as the chain reads it, each molecule as its row writes it, an enzyme or a controller
    too: RAF's phosphorylation drives MEK's step where that writes ``MEK{pS218}``, AKT's no
    ``FOXO{@nucleus}``. Activity alone is read unwritten: a subject whose activity another row
    turns acts active (``EGF activates EGFR``), as does a molecule made new that control
    rows only turn off (``XIAP inhibits CASP3``)."""
    from .constraints import _subjects
    from .mechanisms import _CONTROL, _facets, _turns

    turns = [_turns(s) for s in over]
    writes = []
    for j, row in enumerate(over):
        taken, given = taken_and_made(row)
        new = [m for m, e in given if e > 0 and all(t.name != m.name for t in taken)]
        subjects = _subjects(row)
        for agent in row.real_agent_list():
            name, stated = agent.name, _facets(agent)
            if any(agent is m for m in new):  # active, where control rows only turn it off
                given = {(k, v) for i, s in enumerate(over) if isinstance(s, _CONTROL)
                         for k, v in turns[i].get(name, {}).items() if k not in stated}
                writes += [(agent, k, True) for k, v in given if v is False and (
                    k, True) not in given]
            elif any(agent is x for x in subjects) and agent.activity is None:
                kinds = {k for i in range(len(over)) if i != j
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
    from .mechanisms import _bare, _facets
    from .statements import name_key

    if isinstance(row, Conversion):
        left, right = list(row.obj_from), row.obj_to
    elif isinstance(row, PopulationTransition):
        left, right = [row.source], [row.target]
    else:
        return row
    given = []  # but for what it gives back as it took it (E{pS1} of `E{pS1} -> E + E{pS1}`)
    for m in right:
        if (t := next((t for t in left if name_key(t) == name_key(m)), None)) is not None:
            left.remove(t)
        else:
            given.append(m)
    partners = [(b.agent, [m]) for m in given for b in m.bound_conditions if b.is_bound]
    for m, to in [*((m, [b.agent for b in m.bound_conditions if b.is_bound])
                    for m in given), *partners]:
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
            BoundCondition(_bare(o), False) for o in to if o.name not in held]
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
    (:func:`_chained`), a conversion freeing the partners it leaves out, and what each emits."""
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
    built = []
    for i, s in enumerate(over):
        policy = next((p for p in (MASS_ACTION, INDRA_DEFAULT, BASAL)
                       if (type(s).__name__, p) in REGISTRY and alone(s, p, rows[i])), None)
        if policy is None:
            made = (f" (`{s.subj.name} increases {s.obj_to[0].name}`)" if isinstance(s, Conversion)
                    and s.subj and not s.obj_from and len(s.obj_to) == 1 else "")
            raise MechanismError(
                f"binding {binding!r}: row {rows[i]!r}, a {type(s).__name__}, builds no rule under "
                "the library's own entries, so no path through it can be traced: write it as a "
                f"statement they build{made}, or bind it apart"
            )
        built.append((s, policy, rows[i], None, None))
    model, emissions, *_ = _emit(built, {}, {(type(s).__name__, p): _own_rules(
        REGISTRY[type(s).__name__, p]) for s, p, *_ in built})
    _whole(model, over, emissions)
    for rule in (r for s, e in zip(over, emissions) if isinstance(s, Conversion) for r in e.rules):
        model.rules[rule].delete_molecules = True
    return model, emissions


def _own_rules(policy):
    """``policy``, its rules named after their row: INDRA names one by its agents' tags but not
    their ``-`` (`B{-pS10}` as `B{pS10}`), and builds one name once."""
    def build(stmt: Statement, model: pysb.Model, prefix: str):
        emission = policy(stmt, model, prefix)
        for name in emission.rules:
            (rule := model.rules[name])._export = False
            rule.rename(f"{prefix}_{name}")
        return replace(emission, rules=tuple(f"{prefix}_{name}" for name in emission.rules))

    build.indra_policy = getattr(policy, "indra_policy", "default")
    return build


def _bonds(model: pysb.Model, over: tuple[Statement, ...]
           ) -> dict[tuple[str, str], set[tuple[str, str]]]:
    """:func:`overlap.partners` of ``model``, and those the rows ``over`` write bound."""
    bonds = partners(model)
    for a, b in ((a, c.agent) for s in over for a in s.real_agent_list()
                 for c in a.bound_conditions if c.is_bound):
        ends = [(_n(x.name), get_binding_site_name(y)) for x, y in ((a, b), (b, a))]
        for one, other in (ends, ends[::-1]):
            bonds.setdefault(one, set()).add(other)
    return bonds


def _whole(model: pysb.Model, over: tuple[Statement, ...], emissions: list) -> None:
    """Each bond to any partner written as the partner its row, of ``over``, writes there, in the
    states it writes (INDRA names one site for BRAF and RAF1), or the one the rules bond that site
    to, where that is one alone: what a row reads a molecule bound to counts too (SC of `S{!SC}`),
    and goes with it where a conversion takes it away."""
    from .mechanisms import _facets, _plain, _with_facets

    bonds = _bonds(model, over)
    written = {rule: {(_n(a.name), get_binding_site_name(b.agent)): (
        (_n(b.agent.name), get_binding_site_name(a)), _plain(get_site_pattern(
            _with_facets(Agent(b.agent.name), b.agent, {*_facets(b.agent)})), bound=False))
        for a in s.real_agent_list() for b in a.bound_conditions if b.is_bound}
        for s, e in zip(over, emissions) for rule in e.rules}

    def whole(cp: pysb.ComplexPattern, mine: dict) -> pysb.ComplexPattern:
        mps, numbers = list(cp.monomer_patterns), count(100)
        for i, mp in enumerate(cp.monomer_patterns):
            for site, value in mp.site_conditions.items():
                state, bond = _split(value)
                end, its = mine.get((mp.monomer.name, site), (None, {}))
                ends = {end} if end else bonds.get((mp.monomer.name, site), set())
                if bond is not pysb.ANY or len(ends) != 1:
                    continue
                (name, theirs), n = next(iter(ends)), next(numbers)
                j = next((j for j, other in enumerate(mps) if j != i and other.monomer.name == name
                          and theirs not in other.site_conditions), len(mps))
                mps[j:j + 1] = [model.monomers[name](**(
                    its | (mps[j].site_conditions if j < len(mps) else {}) | {theirs: n}))]
                mps[i] = mps[i].monomer(**(mps[i].site_conditions | {
                    site: n if state is None else (state, n)}))
        return pysb.ComplexPattern(mps, cp.compartment)

    for rule in (r for r in model.rules if not r.delete_molecules):
        rule.reactant_pattern, rule.product_pattern = (pysb.ReactionPattern(
            [None if cp is None else whole(cp, written.get(rule.name, {}))
             for cp in side.complex_patterns])
            for side in (rule.reactant_pattern, rule.product_pattern))
