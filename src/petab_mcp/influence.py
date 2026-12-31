"""What drives the reaction of a joint binding's rows (:data:`statements.JOIN`), read off the
reaction network of them all, in whatever order they are joined.

Each row is built by mass action (the library's own entry where it has one, else INDRA's default,
else a basal step), and BioNetGen expands them into one network: how much of each form each
reaction takes, and what it changes of each (its column of the stoichiometric matrix). An input is
signed by the way more of it changes the flux of the reaction at steady state, whatever the rates;
one that may change it either way is unsigned (:meth:`Network.sign`). A row has a place there where
turning faster it changes that flux too (:meth:`Network.drives`), and something the rate reads
stands for it (:meth:`Network.told`)."""

from __future__ import annotations

import math
import pickle
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from copy import copy, deepcopy
from dataclasses import replace
from enum import Flag, auto
from fractions import Fraction
from functools import cache, cached_property, lru_cache, reduce, wraps
from itertools import combinations, count, product
from math import prod
from operator import or_

import numpy as np
import pysb
import sympy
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
#: The most often one turns in a mode: past it too.
_MOST_TURNS = 1_000_000
def _kept(net: np.ndarray, most: float = np.inf) -> np.ndarray | None:
    """The least sets of species, one a row, of which some amount is kept by every reaction;
    ``None`` past ``most`` on the way."""
    ways = np.eye(net.shape[1])
    for of in net:
        made = ways @ of
        up, down = ways[made > _NONE], ways[made < -_NONE]
        both = [y * -(z @ of) + z * (y @ of) for y in up for z in down]
        ways = np.vstack([ways[abs(made) <= _NONE], *(y / y.max() for y in both)])
        if len(ways) > most:
            return None
        on = ways > _NONE
        ways = ways[[not any((on[j] <= on[i]).all() and (j < i or (on[j] != on[i]).any())
                             for j in range(len(on)) if j != i) for i in range(len(on))]]
    return ways


def _each_apart(mat: np.ndarray) -> list[int]:
    """The first rows of ``mat`` none of which is a sum of the others."""
    out: list[int] = []
    for i in range(len(mat)):
        if np.linalg.matrix_rank(mat[[*out, i]]) > len(out):
            out.append(i)
    return out


class Effect(Flag):
    """What more of something, or its turning faster, does to a flux, by the signs of the terms of
    the change: raises it, lowers it, either, or more than is worked out (:data:`_MOST_TERMS`),
    which counts as doing something; ``NONE`` where it is shown to do nothing. Of several, all
    that any does."""
    NONE = 0
    RAISES = auto()
    LOWERS = auto()
    EITHER = RAISES | LOWERS
    UNSOLVED = auto()

    @property
    def sign(self) -> int | None:
        """1 where it only raises it, -1 where it only lowers it."""
        return {Effect.RAISES: 1, Effect.LOWERS: -1}.get(self)

    @classmethod
    def of(cls, terms: dict[int, int] | None) -> Effect:
        """That of a change of these ``terms`` (:func:`_determinant`)."""
        return cls.UNSOLVED if terms is None else reduce(
            or_, {cls.RAISES if v > 0 else cls.LOWERS for v in terms.values()}, cls.NONE)


#: The most terms a determinant is followed with at once, some 300 bytes each: past it an effect is
#: not worked out.
_MOST_TERMS = 250_000
#: The most terms looked through for what a change shares with what it is divided by.
_MOST_SHARED = 400
#: How many bits of a product say how often it holds each amount, the lowest how many slow flows
#: (:func:`_determinant`).
_BITS = 10
_SLOW = (1 << _BITS) - 1
#: A prime: a number that is no multiple of it is not 0 (:func:`_worth`).
_PRIME = (1 << 64) - 59


def _integral(x: np.ndarray) -> np.ndarray:
    """``x`` in whole numbers of the largest part all of it is made of."""
    values, at = np.unique(x, return_inverse=True)
    parts = [Fraction(v).limit_denominator(_PARTS) for v in values]
    times = math.lcm(*(v.denominator for v in parts))
    return np.array([int(v * times) for v in parts], object)[at].reshape(np.shape(x))


def _determinant(does: np.ndarray, takes: np.ndarray, rates: list[dict[int, int]],
                 slow: int = 0) -> dict[int, int] | None:
    """The terms of the determinant of the matrix that is the sum, over all that turns, of what
    each ``does`` (one for each row) by how often it ``takes`` each (one for each column) by its
    rate, up to a positive factor: how often each product of amounts is in it, where not 0;
    ``None`` past :data:`_MOST_TERMS`. A product is a whole number, :data:`_BITS` bits of it for
    each amount, so that one of two is their sum; those of more than ``slow`` slow flows are let
    go. Column by column, over the rows used, like terms added up at each: next the one that adds
    the fewest rows, a row no later one has used by then."""
    does, takes = _integral(does), _integral(takes)
    cols: list[dict[int, dict[int, int]]] = []
    for its in takes.T:
        cols.append(col := {})
        for r in np.nonzero(its)[0]:
            for i in np.nonzero(does[r])[0]:
                at = col.setdefault(int(i), {})
                for by, v in rates[r].items():
                    at[by] = at.get(by, 0) + v * its[r] * does[r, i]
    every, had, terms = (1 << len(cols)) - 1, set(), {0: {0: 1}}
    while cols:
        k = min(range(len(cols)), key=lambda k: (
            len(cols[k].keys() - had), sum(map(len, cols[k].values()))))
        col = cols.pop(k)
        had |= col.keys()
        due, some = every - sum(1 << i for i in set().union(*cols)), 0
        new: dict[int, dict[int, int]] = {}
        for (used, of), (i, at) in product(terms.items(), col.items()):
            if used >> i & 1 or due & ~(on := used | 1 << i):
                continue
            its, sign = new.setdefault(on, {}), (-1) ** (k + (used >> i).bit_count())
            for b, w in at.items():
                some -= len(its)
                w *= sign
                for a, v in of.items():
                    its[a + b] = its.get(a + b, 0) + v * w
                some += len(its)
                if some > _MOST_TERMS:
                    return None
        terms = {on: {by: v for by, v in of.items() if v and by & _SLOW <= slow}
                 for on, of in new.items()}
    return terms.get(every, {})


@lru_cache(100_000)
def _worth(by: int) -> int:
    """What is left of the product ``by`` over :data:`_PRIME` where each amount is some power
    of 3."""
    return pow(3, by, _PRIME)


def _over(change: dict[int, int], whole: dict[int, int] | None) -> Effect:
    """The effect of a ``change`` of terms of both signs over the ``whole``, positive at any
    steady state that lasts, without what both are a multiple of (A growing by itself less what is
    lost of it, for what only turns it from state to state)."""
    if whole is None or len(change) + len(whole) > _MOST_SHARED:
        return Effect.UNSOLVED
    if not whole:
        return Effect.EITHER
    some = reduce(or_, [*change, *whole])
    amounts = [i for i in range(some.bit_length() // _BITS + 1) if some >> _BITS * i & _SLOW]
    over = sympy.ring([f"x{i}" for i in amounts], sympy.ZZ)[0]
    top, low = (over.from_dict({tuple(by >> _BITS * i & _SLOW for i in amounts): v
                                for by, v in of.items()}) for of in (change, whole))
    both = top.gcd(low)
    top, low = top.quo(both), low.quo(both)
    return {Effect.RAISES: Effect.of(top), Effect.LOWERS: Effect.of(-top)}.get(
        Effect.of(low), Effect.EITHER)


#: What rounding leaves of a change: each is whole numbers times fractions of at most
#: :data:`_PARTS` parts (:func:`_solved`, :meth:`Reactions._modes`), so far less than any it is.
_NONE = 1e-9
_PARTS = 10_000


def _solved(cost: np.ndarray, *then: np.ndarray, **given) -> np.ndarray | None:
    """What solves the linear program ``given`` at the least ``cost``, and of these the least of
    each ``then``, as the fractions they are; ``None`` where nothing does."""
    got = linprog(cost, **{"method": "highs", **given})
    if got.status:
        return None
    for next_ in then:
        rows, most = given.get("A_ub"), given.get("b_ub")
        given |= {"A_ub": np.vstack([*([] if rows is None else [rows]), cost]),
                  "b_ub": np.append([] if most is None else most, _fractions(cost @ got.x))}
        cost, got = next_, linprog(next_, **{"method": "highs", **given})
        if got.status:
            return None
    return _fractions(got.x)


def _fractions(x: np.ndarray) -> np.ndarray:
    """``x``, each number the fraction it is but for rounding."""
    return np.array([float(Fraction(v).limit_denominator(_PARTS)) for v in np.ravel(x)]
                    ).reshape(np.shape(x))


def network(over: tuple[Statement, ...], rows: list[str], composed: Composed,
            steps: frozenset[int]) -> Network:
    """The :class:`Network` of the chain ``over``, its rows prefixed ``rows``, their reaction the
    one its ``steps`` add up to (``composed``)."""
    return _once(Network, over, rows, composed, steps,
                 also=repr((rows, composed.to_json(), sorted(steps))))


def reactions(over: tuple[Statement, ...], rows: list[str] | None = None) -> Reactions:
    """The :class:`Reactions` of the chain ``over``, its rows prefixed ``rows``."""
    rows = rows or [f"r{i}" for i in range(len(over))]
    return _once(Reactions, over, rows, also=repr(rows))


def _once(find, over: tuple[Statement, ...], *more, also: str = ""):
    """``find(over, *more)``, found once per chain and ``also``."""
    if (got := _known.get(key := (find.__name__, also, rows_key(over)))) is None:
        if len(_known) > 512:
            _known.clear()
        got = _known[key] = find(over, *more)
    return got


class Reactions:
    """The reactions a chain's rows run, expanded by BioNetGen: what each takes and changes of each
    species, and what they add up to."""

    def __init__(self, over: tuple[Statement, ...], rows: list[str], scheme=None):
        from .mechanisms import named_agents

        #: What is ever there, where that is known (:class:`Network`).
        self.there: set = set()
        #: What the reaction takes, bound to nothing it does not write, where that is known.
        self.took: np.ndarray | None = None
        #: The flux modes found (:meth:`_modes`).
        self.modes: dict[tuple[bytes, bytes], np.ndarray] = {}
        #: How many rows it has; past them, the scheme's own rule.
        self.n = len(over)
        self.prefix = JOIN.join(rows)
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
        multiple of the change ``of``, by ``low`` to ``high``, any other they hand each other as
        little as they can and in the fewest turns, row ``must`` (else any) turning; on what is
        there with ``spends``: a catalyst used up, some of what that row makes of these species
        left. ``None`` where they cannot. ``net``, what each changes, if of other than species."""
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
        # What no bound holds, held to a change of its own, least of all of what they hand on.
        off = np.eye(len(low))[:, free := np.isinf(low) & np.isinf(high)]
        handed = self._handed(change[:, :len(use)].T)[free]
        change = np.hstack([change, off, -off])
        needs = [np.append(need, np.zeros(2 * off.shape[1])) for need in needs]
        low, high = (np.where(np.isinf(low) & np.isinf(high), 0, x) for x in (low, high))
        same = low == high
        below, above = np.isfinite(high) & ~same, np.isfinite(low) & ~same
        its = np.zeros(change.shape[1] - 2 * len(handed))
        got = _solved(np.r_[its, handed, handed], np.r_[its + 1, ~handed, ~handed],
                      A_eq=change[same] if same.any() else None,
                      b_eq=low[same] if same.any() else None,
                      A_ub=np.vstack([change[below], -change[above], -np.array(needs, float)]),
                      b_ub=np.concatenate([high[below], -low[above], -np.ones(len(needs))]))
        if got is None:
            return None
        out = np.zeros(len(self.net))
        out[use] = got[:len(use)]
        return out

    def ways_back(self, taken: np.ndarray, steps: set[int]) -> dict[int, set[int]]:
        """The rows turning others back, and which: those of a loop, the least rows whose reactions,
        all they hand each other balanced, each lead on round it (a phosphatase, its kinase; past
        the reaction's ``steps``, a source and a drain of one thing). Of these, none that a step the
        others turn back needs to turn (:meth:`needed`, the reaction taking ``taken``), nor, where
        they turn back none, any step, nor, going round nothing these need, any row beside them; of
        rows none needs, none joining molecules, which the rest take apart."""
        out: dict[int, set[int]] = {}
        every = {*range(self.n)}
        ways = {k: self.needed(taken, k, steps) for k in every}
        asked = steps.union(*(ways[k] for k in steps))
        joins = {*self.row[self._joins()].tolist()}
        use = np.nonzero(self.on & (self.row < self.n) & self.net.any(1))[0]
        net, at = np.unique(self.net[use], axis=0, return_inverse=True)
        of = [{*self.row[use[at == x]].tolist()} for x in range(len(net))]
        # Nothing, made into something and back, for the rows beside the steps.
        none = np.array([(c.min() < 0) * 1 - (c.max() > 0) * 1 if not its <= steps else 0
                         for c, its in zip(net, of)])
        both = np.column_stack([net, none])
        rings, beside_ = set(), np.array([not its <= steps for its in of])
        for mode in self._modes(net, self._handed(net)):
            rings |= {frozenset(x) for on in self._loops(mode, both, beside_)
                      for x in product(*(of[x] for x in on))}
        rings = {ring for ring in rings if len(ring) > 1}
        for ring in (x for x in rings if not any(least < x for least in rings)):
            need = steps if ring & steps else asked if ring & asked else asked.union(
                *(ways[k] for k in every - ring))
            for i in ring - need:
                if ring & need or i not in joins or ring <= joins:
                    out.setdefault(i, set()).update(ring & need or ring - {i})
        return out

    def _loops(self, mode: np.ndarray, net: np.ndarray, beside: np.ndarray) -> list[np.ndarray]:
        """The loops of the flux mode ``mode``: its reactions, each changing ``net``, that lead to
        one another and between them leave as it was all that is handed on and those ``beside`` the
        steps change (not Y, of `Y + F -> G + Z`, `G -> F` past `X -> Y`)."""
        on, handed = np.nonzero(mode > _NONE)[0], self._handed(net)
        leads = _closed((net[on] > 0).astype(int) @ (net[on] < 0).T > 0)
        loops = {tuple(on[leads[i] & leads[:, i]]) for i in np.nonzero(leads.diagonal())[0]}
        return [at for some in loops if not (abs(mode[at := np.array(some)] @ net[at])[
            handed & (net[at[beside[at]]] != 0).any(0)] > _NONE).any()]

    def ending(self, steps: set[int], whole: np.ndarray, net: np.ndarray) -> set[int]:
        """The ``steps`` leading on to no other but round a loop, and of a loop those that take
        nothing the reaction does, if any: its change is ``whole``, and ``net`` of each reaction."""
        made, taken = ({k: (net[(self.row == k) & self.on] * sign > 0).any(0)
                        for k in steps} for sign in (1, -1))
        own = net[np.isin(self.row, [*steps]) & self.on]
        on = {k: {k, *(j for j in steps if (taken[j] & self._from_these(made[k], own)).any())}
              for k in steps}
        return {j for k in steps if all(k in on[j] for j in on[k]) for j in {
            j for j in on[k] if not taken[j][whole < 0].any()} or on[k]}

    def _parts(self) -> np.ndarray:
        """How many molecules of each name each species holds."""
        return np.array([[sum(m[0] == n for m in x) for n in self._names()] for x in self.species],
                        float)

    def _names(self) -> list[str]:
        return sorted({m[0] for x in self.species for m in x})

    def add_up(self, scheme: str, over: tuple[Statement, ...], rows: list[str],
               takes: list[Agent], sides: tuple[list, list]
               ) -> tuple[set[int], set[int], list[Agent]]:
        """The rows whose reactions the scheme's reaction, ``scheme`` as it is written, taking
        ``takes`` (``sides``, what it writes of its two), is the sum of: the least sets of them that
        are, each one flux mode; those another way through it (:meth:`_sources`); and the molecules
        going round them. Refused: a scheme that is no such sum, or two of them run apart, or that
        also turns a form its rows leave as it is (S{pS1} of `S -> P`, for `S{-pS1} -> P`, no row
        beside turning S1);
        one leaving out a row that makes what it takes, of nothing the reaction gives; one a row
        beside takes back at a cost, and one beside a row making some of what it makes another way
        (:meth:`_sources`). None of a binding, which may always drive it instead."""
        from .mechanisms import _agent_said, _as_agents, _molecules, _said_reaction, named_agents

        at = np.nonzero(self.row == self.n)[0]
        zero, every = np.zeros(self.net.shape[1]), range(self.n)
        head = f"binding {JOIN.join(rows)!r}: its scheme's reaction, `{scheme}`, "

        # A row uses up what is bound to what it does, where the scheme does and names some of the
        # rest (ARHGDIA, of `RHOA() >> None` and SMURF1's loss of RHOA; not RHOA, of CUL3's of
        # ARHGDIA).
        change, named = self.net @ self._parts(), {_n(a.name) for a in _molecules(takes)}
        freeing = change[[next((p for p in np.nonzero(self.on & (self.row == j))[0] if (
            self.takes[p] == self.takes[r]).all()), r) for r, j in enumerate(self.row)]]
        along = {i: self.whole & (freeing[:, [n in named for n in self._names()]] < 0).any(1) & ~(
            (change < freeing) & (change[i] >= 0)).any(1) for i in at}

        turned_by = [{x for r in e.rules for x in _turns(self.model.rules[r])}
                     for e in self.emissions]

        mps = [mp for side in sides for cp in side if cp is not None for mp in cp.monomer_patterns]
        writes = {mp.monomer.name for mp in mps}
        # The sites it leaves out of the molecules it writes.
        open_ = {(mp.monomer.name, site) for mp in mps for site in mp.monomer.sites} - {
            (mp.monomer.name, site) for mp in mps for site in mp.site_conditions}

        def said(change: np.ndarray, by: frozenset[int] | None = None,
                 but: Iterable[tuple[str, str]] = ()) -> str:
            """The reaction that changes these; that of the rows ``by``, in every state they are in
            but what others alone turn, and those of the sites ``but``."""
            their, other = (set().union(*(turned_by[j] for j in of)) for of in (
                by or (), {*every} - {*(by or ())}))
            return _said_reaction(over, *([(self.model.species[x], abs(n)) for x, n in enumerate(
                change) if n * sign > _NONE] for sign in (-1, 1)), by and {*but, *(other - their)})

        def named(some: Iterable[int]) -> str:
            return " and ".join(repr(rows[j]) for j in sorted(some))

        def sum_(some: Iterable[int], i: int, but: Iterable[int] = ()) -> np.ndarray | None:
            """How often the rows ``some`` turn, not the reactions ``but``, to add up to ``i``."""
            on = np.nonzero(np.isin(self.row, [*some]) & (self.on | along[i]))[0]
            on = on[~np.isin(on, [*but])]
            got = _solved(np.ones(len(on)), A_eq=self.net[on].T, b_eq=self.net[i],
                          method="highs-ds") if len(on) else None
            if got is None:
                return None
            out = np.zeros(len(self.net))
            out[on] = got
            return out

        def mode(some: Iterable[int], i: int) -> np.ndarray | None:
            """As :func:`sum_`, as one flux mode, not turned several times."""
            first = sum_(some, i)
            return next((x for x in (first, *(sum_(some, i, [r]) for r in np.nonzero(first)[0]))
                         if x is not None and self._one(x) and (abs(self._part(x, np.argmax(
                             x))) - abs(self.net[i]) > -_NONE).all()), None)

        flows = {i: [x for some in _least(every, lambda some, i=i: sum_(some, i) is not None)
                     if (x := mode(some, i)) is not None] for i in at if self.net[i].any()}
        sums = {i: [{*self.row[x > 0].tolist()} for x in of] for i, of in flows.items()}
        if not any(sums.values()):
            for i in sums:
                if (x := self.turns(every, zero, zero, of=self.net[i])) is not None:
                    parts = dict.fromkeys(
                        said(part, frozenset(every), open_) for r in np.nonzero(x)[0]
                        if (abs(part := self._part(x, r)) > _NONE).any())
                    raise MechanismError(head + (
                        f"is several turns of its rows: write `{next(iter(parts))}`"
                        if len(parts) == 1 else "is two its rows run apart: write one of `"
                        + "` and `".join(parts) + "`"))
            near = self._nearest({i: along[i] for i in sums})
            near = said(near, frozenset(every)) if near is not None and (
                abs(near) > _NONE).any() else None
            raise MechanismError(
                head + ("changes nothing its rows take" if not sums else
                        "is not its rows' reactions added up" + (
                            f": the nearest they come is `{near}`" if near else "")))
        # On a form its rows turn into one it runs on, it is these and then the other's.
        least = [some for of in sums.values() for some in of]
        flows = {i: kept for i, of in flows.items() if (kept := [x for x, some in zip(
            of, sums[i]) if not any(other < some for other in least)])}
        steps = {j for of in flows.values() for x in of for j in self.row[x > 0].tolist()}
        beside, bound = {*every} - steps, self._binding()
        elsewhere = {x for k in beside for x in turned_by[k]}
        for i in (i for i, of in sums.items() if not of):
            if not any(self._alike(i, j, lambda site: site not in elsewhere) for j in flows):
                raise MechanismError(
                    head + f"also turns `{said(self.net[i])}`, which its rows' reactions do not "
                    "add up to: write the states they take, `" + " + ".join(
                        _agent_said(a) for a in _as_agents(over, [self.model.species[x] for x in
                            self.model.reactions[next(iter(flows))]["reactants"]])) + "`")
        written, kinds = self._as_written(sides)
        # What of a molecule it does not write it only lets go or takes along, it does not change.
        its = writes | {n for n, of in zip(self._names(), change[at].T) if (abs(of) > _NONE).any()}
        its, seen = [any(m[0] in its for m, _ in kind) for kind in kinds], self.net @ written
        # Each reaction of a row beside, on what is there or the rows make.
        start = self.present((self.net[[i for i, of in sums.items() if of]] < 0).any(0))
        there = _grown(start, self.net[self.on], self.takes[self.on])
        turned = ~(self.takes[:, ~there] > 0).any(1) & self.on
        also, others = set(), []
        for i in flows if len(self.species) <= _MOST_SPECIES else ():
            through, more = self._sources(
                seen[i] * its, seen, turned, steps, (written[start] > 0).any(0))
            also |= through & beside
            others += more
        for back, of, change in others:
            if back and not of <= bound:
                raise MechanismError(
                    head + f"is taken back by row {named(of)}, `{said(change)}`, which changes "
                    "more than it does: no rate of its would show that. Bind them apart")
        self._refuse_fed(head, over, rows, {i: of[0] for i, of in flows.items()}, start,
                         written[:, its], self._as_written(sides, writes, states=True)[0],
                         beside, said)
        for back, of, change in others:
            if not back and of & beside - bound:
                way = f", `{said(change)}`" * bool((abs(change) > _NONE).any())
                raise MechanismError(
                    head + f"does some of what, by row {named(of)}, its rows do another way{way}: "
                    "one rate is not both. Bind the rows apart")
        for of, change in self._own_reaction(steps, turned, written, np.any([
                seen[i] * its > 0 for i in flows], 0)):
            raise MechanismError(
                head + f"has nothing in common with row {named(of)} but what it makes, made there "
                f"by another reaction, `{said(change)}`: bind the rows apart")
        free = self.taken(takes)
        loops = [(self._round(t), t > 0) for of in flows.values() for t in of]
        round_, first = (set().union(*(np.nonzero(x)[0] for x in some)) for some in (
            [loop for loop, _ in loops], [self._first(x, start, t, free) for x, t in loops]))
        names = {m[0] for x in first for m in self.species[x]}
        return steps, also, [a for s in over for a in named_agents(s)
                             if _n(a.name) in names and self.forms(a) & round_]

    def _own_reaction(self, steps: set[int], turned: np.ndarray, written: np.ndarray,
                      made: np.ndarray) -> Iterable[tuple[set[int], np.ndarray]]:
        """The rows tied to the ``steps`` by nothing but what is ``made``, of what the reactions
        that ``turned`` take and change as the scheme has it ``written``, where one makes that, and
        that reaction (`J increases P`, or `X -> P by F`, `P -> X by G`, beside `S -> P by E`); not
        where they only copy it (`P + J -> PJ`, `PJ -> P + P + J`), nor what only uses it up, acts
        on E or takes S."""
        row, seen = self.row, self.net @ written
        at, has = np.nonzero(turned & (row < self.n))[0], np.zeros((self.n, len(made)), int)
        for x in at:
            has[row[x]] |= ~made & ((self.takes[x] + abs(self.net[x])) @ written > 0)
        tied = _closed((has @ has.T > 0) | np.eye(self.n, dtype=bool))
        for x in at:
            if tied[row[x], [*steps]].any() or not (seen[x] * made > 0).any():
                continue
            its = at[tied[row[x], row[at]]]
            copies = (self.takes[its] @ written * made > 0).any(1)
            gains = [_solved(-seen[some] @ made, A_ub=-seen[some].T, b_ub=np.zeros(len(made)),
                             bounds=[(0, 1)] * len(some)) @ seen[some] @ made > _NONE
                     for some in (its, its[~copies]) if len(some)]
            if gains != [True, False][:len(gains)]:
                yield {*np.nonzero(tied[row[x]])[0].tolist()}, self.net[x]

    def _refuse_fed(self, head: str, over: tuple[Statement, ...], rows: list[str],
                    flows: dict[int, np.ndarray], start: np.ndarray, written: np.ndarray,
                    acts: np.ndarray, beside: set[int], said: Callable[..., str]) -> None:
        """Refuse a scheme, its reactions each the sum of some of the rows' (``flows``), that leaves
        out a row making what it takes, of what is there at the ``start`` and nothing it makes, or
        that its own leads to, or of nothing, those ``beside`` handing back what of that they use;
        not only turning an activity it leaves unwritten (``acts``, what each species is but for
        that)."""
        from .mechanisms import _agent_said, _as_agents, _bound_both

        at = [*flows]
        took, made = ((self.net[at] * way > 0).any(0) for way in (-1, 1))
        takes = (self.net[self.on] < 0).any(0)
        led = np.any([self._made_of(of, self.net[self.on]) for of in (
            took | (acts[:, (acts[took] > 0).any(0)] > 0).any(1), made)], 0)
        low = np.where(start & ~led, -np.inf, 0)
        apart = np.isin(self.row, [*beside])[:, None] * self.net[:, made]
        beside, every = beside - self._binding(), {*range(self.n)}
        off = self._given_off(self.net[self.on], [*np.nonzero(self.on)[0][:, None]], beside)
        high = np.append(np.where(took | made | ~takes | off, np.inf, 0),
                         np.full(made.sum() + 1, np.inf))
        took = took & ~made
        its = (self.net[at] @ written < -_NONE).any(0)  # each, as it writes it
        for of in (of for of in written.T[its] > 0 if (took & of).any()):
            same = (acts[:, (acts[took & of] > 0).any(0)] > 0).any(1)
            new = self.net[:, same].sum(1)
            low[took] = np.where(of[took], 0, -np.inf)
            net = np.column_stack([self.net, apart, new])
            least = np.append(np.zeros(len(net[0]) - 1), 1)
            # Of nothing, between them (`F + P -> FP`, `FP -> F + P + S`), or else of what is there.
            anew = self.turns(every & beside, least, high, net=net) if made.any() else None
            by = every  # but those that may make it
            while (turns := self.turns(by, np.append(low, least[len(low):]), high, net=net
                                       )) is not None and (
                    not beside & {*self.row[turns > 0]} or not made.any() and not (
                        turns @ self.net < -_NONE).any()):
                on = turns > 0  # but what makes something of nothing, else what makes that
                source = on & (self.net >= 0).all(1)
                by = by - {*self.row[source if source.any() else on & (new > 0)].tolist()}
            turns = anew if turns is None else turns
            if turns is None:
                continue
            x = max(np.nonzero(turns)[0], key=lambda x: (self.row[x] in beside, new[x]))
            j, makes = int(self.row[x]), self.net[x] > 0
            some = made_ if (made_ := makes & took).any() else makes
            names = {m[0] for y in np.nonzero(some)[0] for m in self.species[y]}
            taken = " + ".join(dict.fromkeys(
                _agent_said(a) for a, e in _bound_both(over[j])[1] if e > 0 and _n(a.name) in names)
            ) or " + ".join(_agent_said(a) for a in _as_agents(  # what it lets go
                over, [self.model.species[y] for y in np.nonzero(some)[0]]))
            # The reaction and these, what they make of what it takes all taken.
            i, y = max(product(at, np.nonzero(of)[0]), key=lambda at: (
                (turns @ self.net)[at[1]] * -self.net[at]))
            got, uses = (turns @ self.net)[y], -self.net[i, y]
            whole = got * uses > _NONE and self._part(
                flows[i] * got + turns * uses, x, flows[i])
            whole = said(whole, frozenset(self.row[(flows[i] + turns) > 0].tolist())
                         ) if np.any(abs(whole) > _NONE) and self.turns(
                             every - {j}, whole, whole) is None else ""
            whole *= len({*whole.split(" -> ")}) > 1  # nor one that what is left out of it changes
            raise MechanismError(
                head + f"takes `{taken}`, which row {rows[j]!r} makes: "
                + f"write that row a step of it, `{whole}`, or " * bool(whole) + "bind it apart")

    def _given_off(self, net: np.ndarray, of: list[np.ndarray], beside: Iterable[int]
                   ) -> np.ndarray:
        """The species that, of the changes ``net``, of the reactions ``of``, only those of rows
        ``beside`` make or take, one, not only binding, beside others: they may pile up (Q of `X ->
        P + Q` beside `S -> P`, whatever uses it up with S)."""
        apart, turns = (np.array([np.isin(self.row[x], [*rows]).all() for x in of], bool)
                        for rows in (beside, {*beside} - self._binding()))
        made, own = net > 0, (net[~apart] != 0).any(0)
        uses = (net < 0) & (made.any(0) | own)
        alone = uses[apart & (uses.sum(1) == 1)].any(0)
        return (made & (turns & (made.sum(1) > 1))[:, None]).any(0) & ~own & ~alone

    def _nearest(self, along: dict[int, np.ndarray]) -> np.ndarray | None:
        """What the rows' reactions, those the scheme's may do beside with each (``along``), change,
        one flux mode of them, that is nearest to it, leaving least of what one row makes and
        another takes."""
        n, got = self.net.shape[1], []
        for i, j in product(along, range(self.n)):
            use = np.nonzero((self.row < self.n) & (self.on | along[i]))[0]
            by, off = self.row[use], np.eye(n)
            idle, on = np.zeros(len(use)), self._handed(self.net[use])
            x = _solved(np.append(idle, np.ones(2 * n)), np.concatenate([idle, on, on]),
                        np.append(idle + 1, np.zeros(2 * n)),
                        A_eq=np.hstack([self.net[use].T, off, -off]), b_eq=self.net[i],
                        A_ub=-np.append(by == j, np.zeros(2 * n))[None],
                        b_ub=[-1], integrality=1)
            if x is not None:
                turns = np.zeros(len(self.net))
                turns[use] = x[:len(use)]
                got += [(sum(apart := abs(self.net[i] - part)), apart @ on, *part)
                        for r in np.nonzero(turns)[0] for part in [self._part(turns, r)]
                        if np.any(abs(part) > _NONE)]
        return np.array(min(got)[2:]) if got else None

    def _one(self, turns: np.ndarray) -> bool:
        """Whether only all of ``turns`` leave alike what they do between them: they are one
        elementary flux mode."""
        net = self.net[on := np.nonzero(turns)[0]]
        within = net[:, abs(turns[on] @ net) <= _NONE]
        return len(on) - np.linalg.matrix_rank(within) == 1

    def _part(self, turns: np.ndarray, r: int, own: np.ndarray | None = None) -> np.ndarray:
        """What reaction ``r`` does with the fewest of ``turns``, of those not the ``own`` first,
        one flux mode, that use up or make nothing these do not between them."""
        net = self.net[on := np.nonzero(turns)[0]]
        does = turns[on] @ net
        rest = np.ones(len(on)) if own is None else 1.0 * (own[on] == 0)
        least = np.vstack([on == r, net.T[does > -_NONE], -net.T[does < _NONE]])
        x = _solved(rest, np.ones(len(on)), A_ub=-1.0 * least, b_ub=-1.0 * (
            np.arange(len(least)) == 0), method="highs-ds")
        return x * np.lcm.reduce([Fraction(v).limit_denominator(_PARTS).denominator
                                  for v in x]) @ net

    def _as_written(self, sides: Sequence[list], names: set[str] | None = None,
                    states: bool = False) -> tuple[np.ndarray, list[frozenset]]:
        """What each species is as the scheme writes it, its ``sides``: how many of each molecule,
        of ``names`` if any, in the states and bonds it writes of one, or, ``states``, any but an
        activity, those a bond it writes joins as one; all of any it does not. And what each is."""
        written: dict[str, set[str]] = {}
        for mp in (mp for side in sides for cp in side if cp is not None
                   for mp in cp.monomer_patterns):
            written.setdefault(mp.monomer.name, set()).update(mp.site_conditions)
        kinds: dict[tuple, int] = {}
        out = np.zeros((len(self.species), sum(map(len, self.species))))
        for x, species in enumerate(self.species):
            as_ = [(name, frozenset(
                (site, *map(repr, value if site in written.get(name, sites) else value[:1]))
                for site, value in sites.items() if site in written.get(name, sites) or states and (
                    value[0] not in ("active", "inactive")))) for name, _, sites in species]
            one = [*range(len(species))]  # the same number for those one it writes binds
            for i, j in ((i, bond[0]) for i, (name, _, sites) in enumerate(species)
                         for site, (_, bond) in sites.items()
                         if isinstance(bond, tuple) and site in written.get(name, ())):
                one = [one[i] if k == one[j] and species[j][0] in written else k for k in one]
            for k in {*one}:
                of = frozenset(Counter(m for m, its in zip(as_, one) if its == k and (
                    names is None or m[0] in names)).items())
                if of:
                    out[x, kinds.setdefault(of, len(kinds))] += 1
        return out[:, :len(kinds)], [*kinds]

    def _modes(self, net: np.ndarray, between: np.ndarray) -> np.ndarray:
        """How often each of the reactions ``net`` turns in each of their elementary flux modes, all
        ``between`` them balanced, the least whole numbers: of those balancing one more of it each
        time, the ones with no part another is."""
        if (key := (net.tobytes(), between.tobytes())) in self.modes:
            return self.modes[key]
        # Each in whole numbers, a change in parts (a round's) so many times over.
        times = np.array([math.lcm(*(Fraction(v).limit_denominator(_PARTS).denominator for v in of
                                     )) for of in net], np.int64)
        whole = (net * times[:, None]).round().astype(np.int64)
        modes = np.eye(len(net), dtype=np.int64)
        for made in whole[:, between].T:
            by = modes @ made
            up, down = by > 0, by < 0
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
            modes //= np.gcd.reduce(modes, axis=1, keepdims=True)
            if modes.max(initial=0) > _MOST_TURNS:
                self.refuse_large()
        modes = modes * times
        self.modes[key] = modes = (modes // np.gcd.reduce(modes, axis=1, keepdims=True)
                                   ).astype(float)
        return modes

    def _sources(self, whole: np.ndarray, net: np.ndarray, turned: np.ndarray, steps: set[int],
                 start: np.ndarray) -> tuple[set[int], list[tuple[bool, set[int], np.ndarray]]]:
        """What the reactions that ``turned`` do beside the reaction (``whole``, of what each
        changes, ``net``), by their flux modes, all that goes between the rows balanced, but for
        what they draw of what is there at the ``start`` and none of the reaction's own leads to:
        the rows that are another way through it, beside its ``steps``; and the other reactions that
        no rate of it could show, whether each takes it back, and by which rows. One that does is of
        no step and changes anything else (HK1's `GLC + ATP -> G6P + ADP` beside `G6P -> GLC`) or,
        losing no molecule, it in other amounts (`P + P -> S` beside `S -> P`), but one only joining
        some of what it makes into what it takes undoes part of it (`X + Y -> XY` beside `XY -> W +
        X`). Any other makes some of what it makes (XFP's `X5P + PI -> G3P + ACP` beside TKT's `R5P
        + X5P -> S7P + G3P`, `G3P -> DHAP`), or, it making nothing, uses up what its last steps take
        (IDH2's with NNT's beside IDH3's; HK1's beside HK2's `GLC -> G6P`), but sharing a part of
        it, a conversion of its own as the rest is, beside one more (LYN's ATP to ADP, before SYK's)
        or beside a step turned back, or, of what it takes alone, only feeding a step that makes all
        the reaction does (`S -> I + Q` beside `S -> I`, `I -> P`)."""
        has, gains, full = whole != 0, whole > 0, net
        use = np.nonzero(turned & (self.row < self.n) & net.any(1))[0]
        net, at = np.unique(net[use], axis=0, return_inverse=True)
        of = [use[at == x] for x in range(len(net))]
        parts = self.net @ self._parts()  # Some of a molecule lost, none gained.
        step, last, loses = (np.array([on[x].any() for x in of]) for on in (
            np.isin(self.row, [*steps]), np.isin(self.row, [*self.ending(steps, whole, full)]),
            (parts < 0).any(1) & (parts <= 0).all(1)))
        between = (net > 0).any(0) & (net < 0).any(0) & ~has
        new = self._anew(steps)  # by which it makes some of it of nothing
        start = np.eye(len(whole))[between & start & ~self._made_of(
            (whole < 0) | (full[new] > 0).any(0), net)]
        spare = -np.eye(len(whole))[between & self._given_off(
            net, of, {*range(self.n)} - steps)]

        def alike(c: np.ndarray) -> bool:
            return np.ptp(by := c[has] / whole[has]) < _NONE and by[0] > _NONE and (
                not new.any() or not (c[~has] < -_NONE).any()) and (
                gains.any() or not (c > _NONE).any())  # but nothing made or lost of something

        def both(c: np.ndarray) -> bool:
            return (c > _NONE).any() and (c < -_NONE).any()

        def to(on: np.ndarray, ends: np.ndarray) -> set[int]:
            """The reactions ``on`` that lead to the species ``ends``."""
            return {*on[(net[on][:, self._from_these(ends, -net[on])] > 0).any(1)].tolist()}

        def rows(some: Iterable[int]) -> set[int]:
            return {int(j) for x in some for j in self.row[of[x]]}

        as_, ways, found, short = set(), [], [], []
        modes = self._modes(np.vstack([net, start, spare]), between)
        rounds = [mode > _NONE for mode in modes if not mode[len(net):].any()]
        for mode in sorted(modes, key=lambda mode: not mode[len(net) + len(start):].any()):
            drawn, left = (x.any() for x in np.split(mode[len(net):], [len(start)]))
            half = drawn and left and any((x >= (mode > _NONE))[:len(net)].all() for x in rounds)
            c, on = (mode := mode[:len(net)]) @ net, np.nonzero(mode > _NONE)[0]
            if half or not c.any() and (net[on] < 0).any(1).all():
                continue  # half a loop, or one
            if alike(c) and not any(less < {*on.tolist()} for less in short):
                as_ |= rows(on)
                if not step[on].any():
                    ways.append(rows(to(on, gains) if gains.any() else on))
                continue
            part, spent = has & (abs(c) > _NONE), (c[gains] < -_NONE).any()
            gives = (c[whole < 0] > _NONE).any()
            joined = (whole < 0).sum() == 1 and not (c[whole >= 0] > _NONE).any() and (
                c[gains] > -_NONE).any()
            if gives and spent and not joined and not step[on].any() and (
                    c[~has].any() or np.ptp(c[part] / whole[part]) > _NONE and not loses[on].any()):
                found.append((True, {*on.tolist()}, mode))
            uses = (c < -_NONE) & self._from_these(gains, -net[on])  # to make that, no drain's INH
            # What the reaction takes, made into some of what it makes, a step doing the rest.
            beside, its = ((mode * by) @ net for by in (~step, step))
            some = its.any() and (beside[whole < 0] < -_NONE).any() and not (
                its[whole < 0] < -_NONE).any() and (beside[(net[step] > 0).any(0)] > _NONE).any(
                ) and (c[gains] > _NONE).any() and not (c[gains] > _NONE).all()
            if gives or gains.any() and not (
                    (uses.any() or not (whole < 0).any()) and (c[gains] > _NONE).any()
                    ) or not some and both(c[part]) and np.ptp(
                    c[part] / whole[part]) < _NONE and both(
                    whole[has & ~part]) and (
                    both(c[~has]) or both(((mode * step) @ net)[~part])):
                continue
            if not some and not (beside[gains] > _NONE).any() and not (
                    c[whole >= 0] < -_NONE).any() and ((c < -_NONE).any() if gains.any() else (
                        net[on] < 0).any(1).all()) or not gains.any() and not (
                    last[on].any() or (c[has] < -_NONE).any()):
                continue  # feeding a step, or doing none of what the reaction does
            found.append((False, to(on, gains if gains.any() else between & (
                net[on][last[on]] < 0).any(0)), mode))
            if left:
                short.append({*on.tolist()})
        through = set().union(*(way for way in ways if not any(less < way for less in ways)))
        return through, [(back, rows(some) - (set() if back else as_), sum(
            mode[x] * self.net[of[x][0]] for x in np.nonzero(mode > _NONE)[0])
            / min(mode[mode > _NONE])) for back, some, mode in found]

    def _anew(self, steps: Iterable[int]) -> np.ndarray:
        """The reactions by which the rows ``steps`` make anything of nothing between them (C, by `F
        + G -> FG`, `FG -> F + G + C`): those of each flux mode that does, all they make given
        off."""
        own = np.isin(self.row, [*steps]) & self.on
        out, net = own & (self.net >= 0).all(1), self.net[own]
        most = _solved(-net.sum(1), A_ub=-net.T, b_ub=np.zeros(net.shape[1]), bounds=(0, 1)
                       ) if len(net) else None
        if most is not None and (most @ net > _NONE).any():
            off = -np.eye(net.shape[1])[(net > 0).any(0)]
            modes = self._modes(np.vstack([net, off]), net.any(0)) > 0
            out[own] |= modes[modes[:, len(net):].any(1), :len(net)].any(0)
        return out

    def _round(self, turns: np.ndarray) -> np.ndarray:
        """The species the reactions that turn lead back to themselves."""
        net = self.net[turns > 0]
        return _closed((net < 0).T.astype(int) @ (net > 0) > 0).diagonal()

    def making(self, of: Iterable[int], k: int) -> bool:
        """Whether row ``k`` makes one of the species ``of``."""
        return bool((self.net[(self.row % self.n == k) & self.on][:, [*of]] > 0).any())

    def fed(self, x: Agent, k: int | None = None, back: Iterable[int] = ()) -> set[int]:
        """The rows but those ``back`` that make more of ``x``, or of what of it row ``k`` takes, in
        any state, none giving it back beside another as it goes round, nor, ``k`` using it up
        beside another, of what only that makes (b's MDM2, of `MDM2 + TP53 -> C`, `C -> MDM2`)."""
        given = (self.net > 0) & ((self.net > 0).sum(1) > 1)[:, None] & self._turned_over()
        of, back = [*self.forms(x, k)], {k, *back}
        on = self.on & (np.where(given, 0, self.net)[:, of].sum(1) > 0)
        uses = self.net[(self.row % self.n == k) & self.on]
        if (uses[(uses < 0).sum(1) > 1][:, of] < 0).any():
            back |= self._of_only(k)
        return {*(self.row % self.n)[on].tolist()} - back

    def _of_only(self, k: int) -> set[int]:
        """The rows using up what only row ``k`` makes, or these do of it, and the reaction does not
        take."""
        row, net = (self.row % self.n)[self.on], self.net[self.on]
        took, found, before = False if self.took is None else self.took, {k}, set()
        while found != before:
            others = took | (net[~np.isin(row, [*(before := found)])] > 0).any(0)
            found = before | {*row[(net[:, (net > 0).any(0) & ~others] < 0).any(1) & ~(
                net[:, others] < 0).any(1)].tolist()}
        return found

    def _turned_over(self) -> np.ndarray:
        """The species that go round, taken and given back each beside another."""
        net = self.net[self.on]
        taken, given = ((net[(net * way > 0).sum(1) > 1] * way > 0).any(0) for way in (-1, 1))
        round_ = self._round(self.on * 1) & taken & given
        return round_ if self.took is None else self._first(
            round_, self.start, self.on, self.took)

    def _first(self, round_: np.ndarray, start: np.ndarray, turning: np.ndarray, took: np.ndarray
               ) -> np.ndarray:
        """Of the species ``round_`` that reactions ``turning`` lead back to themselves, those the
        rest cannot start without: any in the smallest sets of a loop's that set all of it going
        (NAD, not the PYR and NADH made of LAC with it), the reaction taking ``took``."""
        out, turns = np.zeros(len(round_), bool), turning & ~(
            self.takes[:, ~_grown(start | round_, self.net[turning], self.takes[turning])] > 0
            ).any(1)
        net, takes = self.net[turns], self.takes[turns]
        leads = _closed((net < 0).T.astype(int) @ (net > 0) > 0)
        for loop in {tuple(np.nonzero(leads[x] & leads[:, x])[0]) for x in np.nonzero(round_)[0]}:
            rest = (start | round_) & ~np.isin(np.arange(len(round_)), loop) | took
            loop = [x for x in loop if round_[x]]
            for n in range(len(loop) + 1):
                if some := [xs for xs in combinations(loop, n) if not (takes[:, ~_grown(
                        rest | np.isin(np.arange(len(round_)), xs), net, takes)] > 0).any()]:
                    out[[x for xs in some for x in xs]] = True
                    break
        return out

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
        joins = self._joins() & ~(self.net @ self._parts()).any(1)
        return {j for j in range(self.n) if joins[(self.row == j) & self.on].all()}

    @staticmethod
    def _handed(net: np.ndarray) -> np.ndarray:
        """The species that of the changes ``net`` some make and some take."""
        return (net > 0).any(0) & (net < 0).any(0)

    @classmethod
    def _led_on(cls, net: np.ndarray) -> np.ndarray:
        """As :meth:`_handed`, but for what only the reverse of what makes it takes (ADP, of `CRE +
        ATP -> PCR + ADP` and its way back)."""
        out = cls._handed(net)
        for y in np.nonzero(out)[0]:
            of = net[net[:, y] != 0]
            out[y] = (np.ptp(of / of[:, [y]], 0) > _NONE).any()
        return out

    @staticmethod
    def _from_these(start: np.ndarray, net: np.ndarray) -> np.ndarray:
        """The species ``start``, and all that the changes ``net`` lead to from them."""
        while (more := start | (net[(net[:, start] < 0).any(1)] > 0).any(0)).sum() > start.sum():
            start = more
        return start

    @classmethod
    def _turned_into(cls, start: np.ndarray, net: np.ndarray) -> np.ndarray:
        """As :meth:`_from_these`, but by no change giving some of ``start`` back."""
        return cls._from_these(start, net[~(net[:, start] > 0).any(1)])

    @classmethod
    def _made_of(cls, start: np.ndarray, net: np.ndarray) -> np.ndarray:
        """As :meth:`_from_these`, but nothing it takes some of itself to make (not the PEP of `PKC
        -> PKM + ADP + PEP`, after `PKM + ADP + PEP -> PKC`, from ADP; but the CQ of `CH -> CQ +
        MPP`, after `CXCL12 + HSC -> CH`, from HSC)."""
        made = np.array([cls._from_these(start, net[net[:, y] >= 0])[y] for y in range(len(start))])
        return cls._from_these(start, np.where((net > 0) & ~made, 0, net))

    def _forms(self, x: Agent) -> list[int]:
        """The species that are ``x``, of those ever there where any is: bound to nothing it does
        not write, where any of these is."""
        every = self._held_as(x) > 0
        there = every & np.isin(np.arange(len(every)), [*self.there])
        return np.nonzero(self._smallest(there if there.any() else every))[0].tolist()

    def _smallest(self, of: np.ndarray) -> np.ndarray:
        """Of the species ``of``, those of the fewest molecules."""
        size = np.array([len(x) or np.inf for x in self.species], float)
        return of & (size == size[of].min(initial=np.inf))

    def forms(self, x: Agent, k: int | None = None) -> set:
        """The species that are ``x``, of those row ``k`` takes where it takes any."""
        some = {*self._forms(x)}
        return {i for i in some if k is not None and self.takes[self.row == k, i].any()} or some

    def holds(self, x: Agent) -> set:
        """The species that are ``x``, or hold it bound to more, but what the steps hand on."""
        return self.forms(x) | (set() if self.large else {*np.nonzero(
            (self._held_as(x) > 0) & ~self._handed(self.net[self.own]))[0].tolist()})

    def becomes(self, x: Agent) -> set:
        """The species that are ``x``, or made of one using it up."""
        some = np.isin(np.arange(len(self.species)), [*self.forms(x)])
        return {*np.nonzero(self._from_these(some, self.net[self.on]))[0].tolist()}

    def _held_as(self, x: Agent) -> np.ndarray:
        """How often each species holds ``x``, its partners in the states it writes them in."""
        from .mechanisms import agent_pattern

        return self._holding(pysb.ComplexPattern(agent_pattern(self.model, x), None))

    def counted(self, x: Agent) -> set:
        """The species a rate reading ``x`` counts, whatever it is bound to."""
        return {*np.nonzero(self._held_as(x))[0].tolist()}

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
        return {x for some in ways for x in some if x < n}

    def _loose(self) -> np.ndarray:
        """The complexes only a binding letting go makes, which is no row's doing (R bound to C
        alone, of ``L binds R``, ``R{!L} binds C``), but what the reaction takes, or a row that
        nothing else can be taken by."""
        bound = np.array([{(m[0], site) for m in x for site, (_, to) in m[2].items() if to
                           } for x in self.species], object)
        some = np.array([bool(of) and of <= self.binds for of in bound]) & ~self.took
        out, on = some & False, self.on
        while (more := some & ~(self.net[on] > 0).any(0)).sum() > out.sum():
            out, on = more, on & ~(self.takes[:, more] > 0).any(1)
        return out & ~np.any([out & False, *(x for way in self.held for held in way for x in [
            held > 0] if x.any() and not (x & ~out).any())], 0)

    def present(self, first: np.ndarray) -> np.ndarray:
        """The species there before any row turns: ``first``, of the reaction; what a row takes that
        none makes, in any state it leaves out, its smallest species where none adds to it; and,
        where these and all made of them leave a row nothing it would use up, what it takes,
        followed back through the rows making it to what none makes (ERK{pT185, -pY187} of the
        ERK{pT185, pY187} MEK makes), or to a loop nothing else leads to."""
        net, takes = self.net[self.on], self.takes[self.on]
        made = (net > 0).any(0)
        there = np.zeros(len(self.species), bool)
        there[:len(first)] = first
        needs = []
        for held in (held for way in self.held for held in way if held.any()):
            x = held > 0
            needs.append(x if (net @ held > 0).any() else self._smallest(x))
        while left := [x for x in needs if not (x & _grown(there, net, takes)).any()]:
            if unmade := [x for x in left if not (x & made).any()]:
                there = there | np.any(unmade, 0)
                continue
            back = self._from_these(np.any(left, 0) & made, (takes > 0) * 1 - (net > 0) * 2)
            if not (new := back & ~made & ~there).any():
                back &= ~_grown(there, net, takes)
                leads = _closed((takes > 0).T.astype(int) @ (net > 0) * np.outer(back, back) > 0)
                new = back & ~(leads & ~leads.T).any(0)
            there = there | new
        return there

    def _expand(self, schemes: list[str]) -> bool:
        """The species the rows make of each molecule free, and of each complex they take and
        none of them binds, in every mix of the states they write its molecules in and those they
        start in, or it may be in where the rule of ``schemes`` takes it and leaves them out;
        whether they are few enough to follow."""
        from .problem_sbml import _expand
        from .regulation import _concrete

        model, bonds = self.model, self.bonds
        made = self.binds = {site for rule in model.rules for site in _bonded(
            rule.product_pattern) - _bonded(rule.reactant_pattern)}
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
        alike: dict[tuple, list[pysb.ComplexPattern]] = {}  # by their molecules' states
        new = [*(pysb.as_complex_pattern(model.monomers[name]()) for name in states), *taken]
        while new:
            had = len(seeds)
            for cp in (x for cp in new for x in mixed(cp)):
                if (x := _concrete(model, cp, bonds)) is None:
                    continue
                some = alike.setdefault(tuple(sorted((mp.monomer.name, *(
                    f"{site}~{_split(v)[0]}" for site, v in sorted(mp.site_conditions.items())))
                    for mp in x.monomer_patterns)), [])
                if any(x.is_equivalent_to(y) for y in some):
                    continue
                seeds.append(x), some.append(x)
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
        self.kept = [[n for n, cp in enumerate(taken) if taken[:n].count(cp) < made.count(cp)]
                     for taken, made in ([[str(cp) for cp in side.complex_patterns
                                           if cp is not None] for side in two] for two in sides)]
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


def _grown(there: np.ndarray, net: np.ndarray, takes: np.ndarray) -> np.ndarray:
    """The species ``there``, and all that the reactions changing ``net``, each taking ``takes``,
    make of them."""
    while (more := there | (net[~(takes[:, ~there] > 0).any(1)] > 0).any(0)).sum() > there.sum():
        there = more
    return there


def _closed(leads: np.ndarray) -> np.ndarray:
    """Which leads on to which, by way of any others, of which leads to which at once."""
    while ((more := leads | (leads.astype(int) @ leads > 0)) != leads).any():
        leads = more
    return leads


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


def _remembered(answer: Callable) -> Callable:
    """The method ``answer`` of a :class:`Network`, worked out once for what it is asked."""
    @wraps(answer)
    def kept(self: Network, *asked, **given):
        key = pickle.dumps((answer.__name__, asked, given))
        if key not in self.known:
            self.known[key] = answer(self, *asked, **given)
        return self.known[key]
    return kept


class Network(Reactions):
    """The reactions of a chain's rows, asked what drives the reaction they are (see the module
    docstring)."""

    def __init__(self, over: tuple[Statement, ...], rows: list[str], composed: Composed,
                 steps: frozenset[int]):
        vars(self).update(vars(reactions(over, rows)))
        #: The rows by which, with each row, an enzyme comes back as it was, and it with what
        #: carries it on the way (:meth:`_turn_over`).
        self.round, self.enzyme = [{j} for j in range(len(over))], [set() for _ in over]
        #: What it was asked, and the answers (:func:`_remembered`).
        self.known: dict[bytes, object] = {}
        self.rounds: list[np.ndarray] | None = None
        self.shed: np.ndarray | None = None
        self.stay: np.ndarray | None = None
        #: Whether its rows make too many forms to follow (:data:`_MOST_SPECIES`).
        self.large = self.large or len(self.species) > _MOST_SPECIES
        #: The rows that drive the reaction, or make it, and those that only use one thing up, by
        #: nothing.
        self.leads, self.loses = set(range(len(over))), set()
        #: What is ever there: what the reaction takes and makes, what else the rows start from
        #: (:meth:`present`), and all they make of these.
        self.there: set = {*range(len(self.species))}
        self.handed: set[int] = set()
        if self.large:
            return
        self.species = [*self.species]
        took, made = (np.any([np.zeros(len(self.species), bool), *(
            self._held_as(x) > 0 for x in xs)], 0) for xs in (
                composed.takes, [x for x, e in composed.makes if e > 0]))
        self.took = self.taken(composed.takes)
        self.on = self.on & ~(self.takes[:, self._loose()] > 0).any(1)
        self.start = self.present(self.took)
        there = _grown(self.start | made, self.net[self.on], self.takes[self.on])
        self.there = {*np.nonzero(there)[0].tolist()}
        self.on = self.on & ~(self.takes[:, ~there] > 0).any(1)
        #: The rows whose reactions add up to it, which turn with it, and these.
        self.steps, self.row = steps, self._beside(steps, composed, took)
        self.own = np.isin(self.row, [*steps]) & self.on
        self._aim(composed)
        #: What the steps hand each other.
        self.handed = {*np.nonzero(self._handed(self.net[self.own]))[0].tolist()}
        lost = self._vacuous(over)
        self.leads = {*self.steps, *(self.row % self.n)[self.on & ~lost].tolist()}
        self.loses = {*(self.row % self.n)[self.on & lost].tolist()} - self.leads

    def _beside(self, steps: Iterable[int], composed: Composed, took: np.ndarray) -> np.ndarray:
        """The row of each reaction; one of the ``steps`` on a molecule the reaction makes, in a
        form, as it writes it, that they alone never turn up from what it ``took``, a row of its own
        beside it, ``n`` on (SHC1 with TAU{pS9}, of `TAU binds SHC1` and a scheme that writes
        TAU{-pS9} on both its sides; K on the P{pT2} a row beside makes, before P{pS1, -pT2})."""
        from .mechanisms import agent_pattern

        own = np.isin(self.row, [*steps]) & self.on
        new = (self.net[self._anew(steps)] > 0).any(0)
        its = self._from_these(took | new, self.net[own])
        sides = [[pysb.ComplexPattern(agent_pattern(self.model, x), None) for x in xs] for xs in (
            composed.takes, [x for x, e in composed.makes if e > 0])]
        forms = self._as_written(sides, {
            mp.monomer.name for cp in sides[1] for mp in cp.monomer_patterns})[0] > 0
        other = (forms & ~forms[its].any(0)).any(1)
        return self.row + self.n * (own & (self.net[:, other] < 0).any(1))

    def _on_others(self, composed: Composed) -> np.ndarray:
        """The reactions of the steps' rows using up a molecule the reaction takes in a form it does
        not take, and that they alone never make of what it does."""
        from .mechanisms import _molecules

        names = {a.name for a in _molecules(composed.takes)}
        took = np.any([self.took, *(self._held_as(x) for x in composed.takes)], 0)
        its = self._from_these(took | (self.net[self._anew(self.steps)] > 0).any(0),
                               self.net[self.own])
        of = np.array([any(m[0] in names for m in x) for x in self.species])
        return self.own & (self.net[:, of & ~its] < 0).any(1)

    def midway(self, x: Agent) -> set[int]:
        """The steps making more of ``x``, in a form that the reaction neither takes nor makes, and
        that they use up on the way to what it makes: not an enzyme they give back (E and ES of ``E
        + S -> ES``, ``ES -> E + P``), nor a by-product another uses up, nor what they only turn
        from one form of ``x`` into another."""
        if self.large:
            return set()
        net, takes, *_, row, _ = self.plain
        net, takes, row = (of[np.isin(row, [*self.steps])] for of in (net, takes, row))
        on = made = np.any([net[0] != net[0], *(w > 0 for w in self.products)], 0)
        while (more := on | (takes[(net[:, on] > 0).any(1)] > 0).any(0)).sum() > on.sum():
            on = more
        its = np.nonzero((net != 0).any(0) & ~self.took & ~made)[0]
        on = on & ~np.isin(np.arange(len(on)), its[(_kept(net[:, its]) > _NONE).any(0)])
        on = on & (net < 0).any(0) & ~self.took & ~made
        forms = self._forms(x)
        return {*row[(net[:, forms].sum(1) > 0) & (
            net[:, [i for i in forms if on[i]]] > 0).any(1)].tolist()}

    def _vacuous(self, over: tuple[Statement, ...]) -> np.ndarray:
        """Which reactions beside the steps', nothing catalysing them, only use up one thing, what
        the reaction makes or no other row does, for nothing a row takes or the steps make (the
        enzyme E of `E -> X`): they drive nothing but that (M of `M + E -> X`, E)."""
        from .constraints import _subjects
        from .mechanisms import _turns

        acts = np.array([any(x.name not in _turns(s) for x in _subjects(s)) for s in over] + [
            False] * self.n)[self.row % self.n] | self.catalysed
        fed = (self.net < 0) & ~np.any(self.goals, 0) & (self.turned | np.array([
            (self.net[self.on & (self.row != j)] > 0).any(0) for j in self.row]))
        only_lost = ((self.net < 0).sum(1) == 1) & (self.net <= 0).all(1)
        return ((self.net < 0).sum(1) == 1) & ~(acts | fed.any(1) | ((self.net > 0) & (
            ((self.takes > 0) & ~(only_lost[:, None] & (self.net < 0)))[
                self.on & (self.row < self.n)].any(0) | (
                self.net[self.own] > 0).any(0))).any(1)
            ) & ~np.isin(self.row, [*self.steps])

    def _aim(self, composed: Composed) -> None:
        """How much each species holds of what the reaction makes (``goals``), or, making nothing,
        how often its steps turn, counted as one more species."""
        goals = [x for x, e in composed.makes if e > 0]
        self.goals = [w / w[w > 0].min() for x in goals if (w := self._held_as(x)).any()]
        if not self.goals:
            last = np.isin(self.row, [*self.ending(
                {*self.steps}, -1 * self.took, self.net)]) & self.own
            self.species.append([])
            self.net = np.column_stack([self.net, last])
            self.takes = np.column_stack([self.takes, 0 * self.own])
            self.start, self.took = (np.append(x, False) for x in (self.start, self.took))
            self.goals = [np.eye(len(self.species))[-1]]
        #: What the steps make, and the reaction, and the names of the latter.
        self.made = (self.net[self.own] > 0).any(0) | np.any(self.goals, 0)
        self.ends = {x.name for x, _ in composed.makes}
        #: How much each species holds of each product, for each time the reaction turns.
        self.products: list[np.ndarray] = []
        for x, e in composed.makes:
            if any(x is g for g in goals) and (w := self._held_as(x)).any():
                w = np.append(w, np.zeros(len(self.species) - len(w))) / w[w > 0].min()
                if same := [k for k, (v, _) in enumerate(self.products) if (v == w).all()]:
                    self.products[same[0]] = w, self.products[same[0]][1] + e
                else:
                    self.products.append((w, e))
        self.products = [w / float(e) for w, e in self.products] or self.goals
        #: The network as BioNetGen writes it, no turnover read as one (:meth:`sign`).
        self.plain, self.narrow = (tuple(of[on] for of in (
            self.net, self.takes, self.way, self.scale, self.row, self.own))
            for on in (self.on, self.on & ~self._on_others(composed)))
        self._turn_over()

    def sign(self, x: Agent, rows: set[int] | None = None) -> Effect:
        """What more of ``x``, in each form it stands for, does to the reaction: the change of its
        flux at steady state, whatever the rates. What the rows start from flows in and everything
        flows out at one rate, but the forms of a molecule going round (:meth:`_rounds`): more of
        one is more of them all. The flux is the least any product flows out with, for each time the
        reaction makes it. Of what the reaction takes or makes, ``rows`` alone see more of it, and
        of a complex only those naming its molecule (more CSK{!SRC} is no more SRC for a row naming
        SRC alone)."""
        if self.large:
            return Effect.EITHER
        forms, limiting, name = self._forms(x), self._limiting(), _n(x.name)
        spent = np.ones(len(self.plain[0]), bool)
        if beside := {m[0] for i in forms for m in self.species[i]} - {name}:
            named = {j for j, names in enumerate(self.rows) if name in names}
            if any(beside & names for j, names in enumerate(self.rows) if j not in named):
                if rows is None:  # used up, it is not lost; turned from form to form, it is
                    spent = self.plain[0][:, forms].sum(1) >= 0
                rows = named if rows is None else rows & named

        def of_all(ways: Iterable[Effect]) -> Effect:
            on = Effect.NONE
            for way in ways:
                if (on := on | way) and on.sign is None:
                    break
            return on

        told = of_all(self._flux(forms, rows, w, spent=spent) for w in limiting)
        if told and told.sign is None and spent.all():
            its = of_all(self._settled(i, rows, w) for i in forms for w in limiting)
            told = its if not its or its.sign else told | its
        return told

    def _settled(self, x: int, rows: set[int] | None, goal: np.ndarray) -> Effect:
        """As :meth:`_flux`, of the steady states where ``goal`` flows out the slowest alone, its
        terms those in how fast the reactions run there (:meth:`_running`)."""
        if self._stays().any():
            return Effect.EITHER
        if (ways := self._running(goal)) is None:
            return Effect.UNSOLVED
        there = np.array([len(of) > 0 for of in ways[1]])
        if not there[goal > 0].any():
            return Effect.NONE
        if rows is None and self.plain[0][:, x].any() and not there[x]:  # none of it to go by
            return Effect.EITHER if self._moves([x], rows, goal) else Effect.NONE
        return Effect.of(_determinant(*self._terms([x], rows, goal, held=~there, ways=ways)))

    @_remembered
    def _running(self, goal: np.ndarray) -> tuple[list[dict[int, int]], ...] | None:
        """How fast each reaction runs, and how much there is of each species, at the steady states
        where ``goal`` flows out the slowest alone, each a sum of the ways they may run at once,
        each of these some positive amount; ``None`` where they are too many."""
        net, shed = self.plain[0], self._sheds()
        n, rounds = net.shape[1], np.array(self._rounds()).reshape(-1, net.shape[1])
        moved, round_ = (net != 0).any(0), (rounds > 0).any(0)
        fed, goes = self._fed() & moved & ~round_, np.nonzero(round_)[0]
        # What each reaction, inflow and form of an amount kept (what it sheds) makes of each.
        makes = np.vstack([net, np.eye(n)[fed], *(
            shed[shed[:, i] < 0].sum(0, keepdims=True) for i in goes)]) * moved
        least = np.hstack([makes[:, moved & ~round_],
                           makes @ (np.array(self.products) - goal).T]).T
        least = least[(least < -_NONE).any(1)]
        ways = _kept(np.vstack([np.hstack([least, -np.eye(len(least))]), np.hstack(
            [makes[:, goes].T, np.zeros((len(goes), len(least)))])]), 400)
        if ways is None:
            return None
        ways = ways[:, :len(makes)]
        amount = np.where(round_, 0, ways @ makes)
        amount[:, goes] = ways[:, len(makes) - len(goes):]
        its = _integral(np.hstack([ways[:, :len(net)], amount]))
        its = [{1 << _BITS * i: v for i, v in enumerate(of, 1) if v} for of in its.T]
        return its[:len(net)], its[len(net):]

    def drives(self, k: int, xs: Iterable[Agent]) -> bool:
        """Whether row ``k``, and those it turns an enzyme with, turning faster changes at steady
        state the flux of the reaction (:meth:`sign`), or, another row undoing all it does (``CRE +
        ATP -> PCR + ADP`` beside ``PCR + ADP -> CRE + ATP``), how much there is of one of ``xs``
        that is no enzyme going round."""
        if self.large:
            return True
        rows, its = self.round[k], self.narrowed
        return self._turned_by(rows) and its._turned_by(rows) or any(
            its._moves(None, rows, 0 * self.products[0], self.counted(x)) and
            its._turned_by(rows, [x]) for x in xs if not self.turned[self._forms(x)].any())

    def between(self, k: int, xs: Iterable[Agent]) -> bool:
        """Whether row ``k``, and those it turns an enzyme with, only turn one amount the rate
        reads into another: a molecule the reaction takes, or one of ``xs``, each with one form."""
        if self.large:
            return False
        net, row = self.plain[0], self.plain[4]
        its = net[np.isin(row % self.n, list(self.round[k]))]
        its = its * ~np.array([bool(self.turned[z]) for z in range(net.shape[1])])
        moved = (net != 0).any(0)
        made = np.any([w > 0 for w in self.products], 0)
        took: dict[tuple, list[int]] = {}
        for z in np.nonzero(self.took)[0]:
            took.setdefault(tuple(m[0] for m in self.species[z]), []).append(z)
        ways = [*took.values(), *map(self._forms, xs)]
        read = np.isin(np.arange(net.shape[1]), [
            z for way in ways for z in way if sum(moved[way]) == 1]) & ~made
        return bool(len(its)) and all(
            (r < 0).any() and (r > 0).any() and read[r != 0].all() for r in its)

    def _rounds(self) -> list[np.ndarray]:
        """The amounts nothing changes that need no more flowing in, as how much of it each species
        holds: nothing the reaction takes or makes, and every reaction running on without (E and ES
        of ``E + S -> ES``, ``ES -> E + P``; not GSK3B, only ever phosphorylated)."""
        if self.rounds is None:
            net = self.plain[0]
            made = np.any([w != 0 for w in self.products], 0)
            its = np.nonzero((net != 0).any(0) & ~self.took & ~made)[0]
            kept = np.zeros((len(of := _kept(net[:, its])), len(made)))
            kept[:, its] = of
            fed = self._fed()

            def running(closed: np.ndarray) -> float:
                """How many reactions run, at some steady state with none of ``closed`` flowing."""
                spent = np.vstack([-net[:, ~(fed & ~closed)].T, net[:, closed].T])
                each = np.eye(len(net))
                got = _solved(np.append(np.zeros(len(net)), -np.ones(len(net))), A_ub=np.vstack([
                    np.hstack([spent, 0 * spent]), np.hstack([-each, each])]),
                    b_ub=np.zeros(len(spent) + len(net)),
                    bounds=[(0, 1000)] * len(net) + [(0, 1)] * len(net))
                return 0 if got is None else got[len(net):].sum()

            every = running(made & False)
            self.rounds = [of for of in kept if running(of > _NONE) > every - 1e-6]
        return self.rounds

    def _fed(self) -> np.ndarray:
        """What flows in: what the reaction takes and the rows start from, but its products and
        what the rows make of these, each in its smallest form, and the rest (BPG and PEP, where
        the ATP they need is made), those that hold something else last (:meth:`_held_by`)."""
        first = (self.took | self.start) & ~np.any([w > 0 for w in self.products], 0)
        net, takes = self.plain[:2]
        its = np.nonzero((net != 0).any(0) & ~self.took & ~np.any([
            w != 0 for w in self.products], 0))[0]
        kept = np.isin(np.arange(net.shape[1]), its[(_kept(net[:, its]) > _NONE).any(0)])
        held = np.isin(np.arange(net.shape[1]), [*self._held_by(kept)]) & ~self.took
        rest = first & (self.took | kept & ~held | ~(net > 0).any(0))
        made = np.any([self._smallest(w > 0) for w in self.products], 0)
        fed = first & ~(_grown(rest | made, net, takes) & ~rest)
        return fed & ~(held & _grown(fed & ~held, net, takes))

    def _held_by(self, round_: np.ndarray) -> dict[int, np.ndarray]:
        """Each form of the amounts ``round_`` that holds something else, and the forms it goes
        back to once that is gone (E of the ES of ``E + S -> ES``, ``ES -> E + P``)."""
        net, n = self.plain[0], self.plain[0].shape[1]
        # Each form a reaction alone makes of these amounts, the others it is made of, and whether
        # by taking on what flows: not in exchange (PCR of ``CRE + ATP -> PCR + ADP``).
        its = [(x, np.where(np.arange(n) == x, 0, -r * round_ / r[x]), on)
               for r in net if ((r > 0) & round_).sum() == 1 and (r[round_] < 0).any()
               for x, on in [(int((r * round_).argmax()), (r[~round_] < 0).any())]
               if not (on and (r[~round_] > 0).any())]
        # What is made of what takes such on, itself taking none, is as free as that.
        full, free = {x for x, _, on in its if on}, np.zeros(n, bool)
        free[[y for _, of, on in its if on for y in np.nonzero(of)[0] if y not in full]] = True
        while more := {x for x, of, _ in its if x not in full and not (free[x] or of[~free].any())}:
            free[[*more]] = True
        back: dict[int, np.ndarray] = {}

        def through(of: np.ndarray) -> np.ndarray:
            return sum((of[y] * back.get(y, np.eye(n)[y]) for y in np.nonzero(of)[0]), np.zeros(n))

        while True:
            new: dict[int, list[np.ndarray]] = {}
            for x, of, on in its:
                if not free[x] and x not in back and (of[[*back]].any() if back else on) and not (
                        to := through(of))[x]:
                    new.setdefault(x, []).append(to)
            leads = np.zeros((n, n), bool)
            for x, of in new.items():
                leads[x] = np.any(of, 0)
            leads = _closed(leads)
            if not (new := {x: np.mean(of, 0) for x, of in new.items() if not leads[x, x]}):
                return back
            back |= new
            for _ in new:
                back = {x: through(of) for x, of in back.items()}

    def _sheds(self) -> np.ndarray:
        """What each form of an amount kept (:meth:`_rounds`) goes back to once what it took on
        flows out (:meth:`_held_by`), where it makes nothing of that on the way to a product (X of
        the SX of ``S + X -> SX``, ``SX -> S + X``, and L of the LR of ``L + R -> LR``, ``LR -> L``;
        not E of the ES of ``E + S -> ES``, ``ES -> E + P``)."""
        if self.shed is None:
            net, n = self.plain[0], self.plain[0].shape[1]
            round_ = np.any([net[0] != net[0], *self._rounds()], 0)
            back = self._held_by(round_)
            stays = np.any([round_ & False, *map(self._works, self._rounds())], 0)
            self.shed = np.array([of - np.eye(n)[x] for x, of in back.items() if not stays[x]]
                                 ).reshape(-1, n)
        return self.shed

    def _works(self, amount: np.ndarray) -> np.ndarray:
        """The forms of the ``amount`` a turn leaving it as it was goes by, making something else,
        no amount kept, on the way to a product, which no row of the turn makes alike of what is
        free (C of ``A binds B``, ``A -> C``)."""
        net, held = self.plain[0], amount > 0
        on, takes = np.any([w > 0 for w in self.products], 0), self.plain[1] > 0
        while (more := on | takes[(net[:, on] > 0).any(1)].any(0)).sum() > on.sum():
            on = more
        on &= ~np.any([held, *self._rounds()], 0)
        apart = ~(net[:, held] != 0).any(1)

        def alike(turn: np.ndarray) -> bool:
            does = turn @ net
            return any(np.allclose(does, r * (does @ r) / (r @ r)) for r in net[
                apart & np.isin(self.plain[4], self.plain[4][turn > _NONE])])

        return held & np.any([held & False, *(
            (net[turn > _NONE] != 0).any(0) for turn in _kept(net[:, held].T)
            if ((turn @ net)[on] > 1e-9).any() and not alike(turn))], 0)

    def _stays(self) -> np.ndarray:
        """The forms that flow out as the one an enzyme binds things as, where that alone is made
        or removed by anything else: those it works by (:meth:`_works`)."""
        if self.stay is None:
            self.stay = np.any([self.plain[0][0] != self.plain[0][0], *(
                self._works(weighs) & ~free for weighs, free in self.freed)], 0) & ~np.any(
                    [self.plain[0][0] != self.plain[0][0], *(of > 0 for of in self._rounds())], 0)
        return self.stay

    @_remembered
    def _limiting(self) -> list[np.ndarray]:
        """The products that may flow out the slowest: at some steady state slower than each other
        that is not always as fast."""
        net = np.vstack([self.plain[0], self._sheds()])
        round_ = np.any([self._stays(), *self._rounds()], 0)
        fed = self._fed() & ~round_
        flows = np.array([w @ net.T for w in self.products])  # each turn's, of each product

        @cache
        def slower(i: int, *others: int) -> bool:
            gaps = np.column_stack([flows[i] - flows[[*others]], np.ones(len(others))])
            spent = np.vstack([-net[:, ~fed].T, net[:, round_].T])
            got = _solved(np.append(np.zeros(len(net)), -1), A_ub=np.vstack([
                gaps, np.column_stack([spent, np.zeros(len(spent))])]),
                b_ub=np.zeros(len(others) + len(spent)), bounds=[(0, 1)] * (len(net) + 1))
            return got is not None and got[-1] > _NONE

        its = range(len(self.products))
        differ = [[j for j in its if j != i and (slower(i, j) or slower(j, i))] for i in its]
        return [w for i, w in enumerate(self.products) if not differ[i] or slower(i, *differ[i])]

    def _flux(self, *asked, **given) -> Effect:
        """What more of an input, or rows turning faster, does to a flux (:meth:`_terms`)."""
        does, takes, *rates = self._terms(*asked, **given)
        if (effect := Effect.of(change := _determinant(does, takes, *rates))) is Effect.EITHER:
            return _over(change, _determinant(does[:, :-1], takes[:, :-1], *rates))
        return effect

    @_remembered
    def _moves(self, *asked, **given) -> bool:
        """Whether that does anything to it, as it is taken to where that is not worked out: only
        what is shown to do nothing keeps a row or an input from counting. A change not 0 for some
        amounts is one; else its terms are all added up."""
        does, takes, rates, slow = self._terms(*asked, **given)
        some = _determinant(does, takes, [
            {by & _SLOW: v * _worth(by) for by, v in of.items()} for of in rates], slow)
        return any(v % _PRIME for v in (some or {}).values()) or (
            _determinant(does, takes, rates, slow) != {})

    def _terms(self, forms: Iterable[int] | None, rows: set[int] | None, goal: np.ndarray,
               seen: Iterable[int] = (), spent: np.ndarray | None = None,
               back: np.ndarray | None = None, held: np.ndarray | None = None,
               ways: tuple[list[dict[int, int]], ...] | None = None) -> tuple:
        """The matrix (as :func:`_determinant` takes it) whose determinant, over that of all but its
        last row and column, positive at any steady state that lasts, is the change of how much of
        ``goal`` flows out, or of how much there is of the species ``seen`` in all, with more of
        the ``forms``, or with the ``rows`` turning faster, given ``back`` what they use up of
        these, and the species ``held`` as they are, counting what the rows use up of the forms only
        where ``spent`` (Cramer's rule). Its rows are how fast each species between is used up, and
        what is asked of; its columns how much there is of each of these, and the input. Each
        reaction runs at a constant times the amounts it takes, or as fast as ``ways`` says
        (:meth:`_running`). What goes round flows in and out ever slower: only the terms with one
        such flow for each amount kept count."""
        net, takes, way, scale, row, _ = self.plain
        (m, n), shed, eye = net.shape, self._sheds(), np.eye(net.shape[1])
        rounds, leaves = np.array(self._rounds()).reshape(-1, n), ~self._stays()
        spent = np.ones(m, bool) if spent is None else spent
        # An amount of each species, more of each, and a constant for each way.
        each = [1 << _BITS * i for i in range(1, 2 * n + int(way.max()) + 2)]
        if ways is None:
            *sizes, one = _integral(np.append(scale, 1))
            ways = [{each[2 * n + w] + sum(each[x] * int(of[x]) for x in np.nonzero(of)[0]): v}
                    for w, of, v in zip(way, takes, sizes)], [{by: one} for by in each[:n]]
        runs, amounts = ways
        slow = (rounds > 0).any(0).astype(int).tolist()
        flows = [{by + ever: v for by, v in of.items()} for of, ever in zip(amounts, slow)]
        moved = (net != 0).any(0) & (True if held is None else ~held)
        seen = np.isin(np.arange(n), [*seen])
        its = np.array([rows is None or j % self.n in rows for j in row])
        # What the input adds to: what that changes, and of the goal, how often, and how fast.
        more = [] if forms is not None else [
            (net[r] if back is None else np.where(back, net[r].clip(0), net[r]), 0, 1, runs[r])
            for r in np.nonzero(its)[0]]
        for x in forms or []:
            if rows is None and moved[x] and spent.all():  # an inflow, none of the goal
                more.append((eye[x], -goal[x], 1, {each[n + x] + slow[x]: 1}))
                continue
            for r in np.nonzero(its & (takes[:, x] > 0))[0]:  # of several forms, as much of each
                by = each[x] if len(forms) > 1 else 0
                more.append((np.where((eye[x] > 0) & ~spent[r], net[r].clip(0), net[r]), 0,
                             takes[r, x], {of - by: v for of, v in runs[r].items()}))
        # The reactions, those of ``back`` turning as they did; what the forms held shed; what
        # flows out; what is seen; and the input.
        does = np.vstack([-net, -shed, eye * leaves, 0 * eye, *(-of for of, *_ in more)])
        turns = np.vstack([takes * (True if back is None else ~its[:, None]), shed < 0, eye, eye,
                           np.zeros((len(more), n))])
        rates = [*runs, *(amounts[int(of.argmin())] for of in shed), *flows, *amounts,
                 *(of for *_, of in more)]
        none = np.zeros(m + len(shed))
        asked = np.concatenate([none, goal * leaves, seen, [of for _, of, *_ in more]])
        drive = np.concatenate([none, 0 * goal, 0 * goal, [of for *_, of, _ in more]])
        # The species between: which the input leads to, and lead to what is asked of.
        leads = _closed((turns.T @ (does != 0) > 0) & moved & moved[:, None] | (eye > 0))
        after = leads[(does[drive != 0] != 0).any(0) & moved].any(0)
        on = after & leads[:, ((goal != 0) | seen) & moved].any(1) & moved
        return (np.column_stack([does[:, on], asked]), np.column_stack([turns[:, on], drive]),
                rates, len(_each_apart(rounds[:, on])))

    def _between(self, net: np.ndarray) -> np.ndarray:
        """What only the reactions ``net`` beside the steps make, using it up, and take."""
        return self._led_on(net) & ~self.made & ~(self.net[self.own] < 0).any(0)

    @cached_property
    def narrowed(self) -> Network:
        """The network but for the steps' reactions on another form of what the reaction takes, that
        are none of it (CREBBP's of CTNNB1{pS33}, beside a scheme taking CTNNB1{-pS33})."""
        return self._only(self.narrow)

    def _only(self, plain: tuple[np.ndarray, ...]) -> Network:
        """The network of the reactions ``plain`` alone, on what is there or they make."""
        net, takes, *_ = plain
        made = np.any([w > 0 for w in self.products], 0)
        on = ~(takes[:, ~_grown(self.start | made, net, takes)] > 0).any(1)
        if on.sum() == len(self.plain[0]):  # all of them
            return self
        out = copy(self)
        out.plain, out.known = tuple(of[on] for of in plain), {}
        out.rounds = out.shed = out.stay = None
        return out

    def takes_part(self, x: Agent) -> set[int]:
        """The steps taking ``x``, or turned by it, and the rows beside them that :meth:`pass_on`
        it, or would but for another undoing them (:meth:`alone`)."""
        if self.large:
            return {j for j, names in enumerate(self.rows) if _n(x.name) in names}
        its = {*(self.row % self.n)[self.on & (
            self.takes[:, self._forms(x)] > 0).any(1)].tolist()}
        return {k for k in its & self.leads if k in self.steps or self.pass_on(k, x) or (
            not self._turned_by(self.round[k]) and self.alone(k))}

    def pass_on(self, k: int, x: Agent) -> bool:
        """Whether row ``k`` changes the flux of the reaction given back what it uses up of
        ``x``."""
        of = np.isin(np.arange(len(self.species)), self._forms(x))
        held = [None, *([of & self.took] if (of & self.took).any() else [])]
        return self.large or all(any(self._moves(None, self.round[k], w, back=of, held=on)
                                     for w in self._limiting()) for on in held)

    def alone(self, k: int) -> bool:
        """Whether row ``k`` changes the flux of the reaction given how much there is of each form
        of what the rows only turn round."""
        return any(self._moves(None, self.round[k], w, held=sum(self._rounds(), 0 * w) > 0)
                   for w in self._limiting())

    def counts(self, x: Agent, read: Iterable[Agent]) -> bool:
        """Whether more of ``x`` changes the flux of the reaction, or how much there is of another
        amount ``read``, or it goes round by rows that each would (:meth:`alone`)."""
        return self.large or any(self._moves(self._forms(x), None, w, held=held)
                                 for held in (self._kept_of([]), self._kept_of([x, *read]))
                                 for w in self._limiting())

    def _turned_by(self, rows: set[int], given: Iterable[Agent] = ()) -> bool:
        """Whether the ``rows`` turning faster changes the flux of the reaction, ``given`` how much
        there is of these, where the rows only turn them round."""
        return len(self.plain[0]) > 0 and any(
            self._moves(None, rows, w, held=self._kept_of(given)) for w in self._limiting())

    def _kept_of(self, xs: Iterable[Agent]) -> np.ndarray:
        """The forms of the amounts kept (:meth:`_rounds`) that any of ``xs`` is one of."""
        of = [z for x in xs for z in self._forms(x)]
        return np.any([self.took & False, *(w > 0 for w in self._rounds() if w[of].any())], 0)

    def told(self, xs: Iterable[Agent], acts: list[list[Agent]], takes: list[list[Agent]],
             subjects: list[list[Agent]]) -> set[int]:
        """The rows the amounts of ``xs`` stand for: those ``xs`` acts in (``acts``, what each acts
        by), and on from there, on the ways to the reaction that pass no row twice, each acting by
        what the one before it changes, or taking what that does. One acting by what no other
        changes (an enzyme, ``subjects`` or one it is turned with, too) is so stood for only by one
        making what it takes, which takes nothing it makes in turn, and where it uses up none of
        what the reaction is made through."""
        if self.large:
            return set(range(self.n))
        made, every = np.any([w > 0 for w in self.products], 0), self.row % self.n
        row = np.where(self.on, every, -1)

        def seen(x: Agent, k: int, row: np.ndarray = row) -> np.ndarray:
            """Which species of ``x``, whatever it is bound to, row ``k`` takes."""
            its = (self.takes[row == k] > 0).any(0) & (self._held_as(x) > 0)
            return its if its.any() else np.isin(np.arange(len(its)), [*self.forms(x, k)])

        def ends(x: Agent, k: int) -> bool:
            """Whether ``x``, as row ``k`` takes it, is what the reaction makes and not takes."""
            return x.name in self.ends and bool(
                made[of := seen(x, k)].any() and not self.took[of].any())

        through = [of for j in self.steps for t in [*acts[j], *takes[j]]
                   if not self.took[of := seen(t, j, every)].all()] + [made]
        # Those each may be stood for by.
        after: list[set[int]] = []
        for k in range(self.n):
            its, own = set(), self.net[np.isin(row, [*self.round[k]])]
            by = subjects[k] or [x for x in acts[k] if self.forms(x) & self.enzyme[k]]
            # What goes on before row k alone, taking nothing it makes.
            back = (self.takes[:, (own > 0).any(0)] > 0).any(1)
            fore = ~back & ~np.isin(row, [k, *(i for j in {*row[back]} - {-1} for i in self.round[j]
                                               if len(self.round[j]) > 1)])
            lead = np.ones(len(row), bool) if by else fore & ~np.isin(row, [*self.steps])
            # A row turning what row k acts by before it alone hands it on.
            first = lead & ~np.isin(row, row[back])
            alone = by or [x for x in acts[k] if not (
                abs(self.moves[lead][:, seen(x, k)].sum(1)) > _NONE).any() and not (
                abs(self.moves[first][:, seen(x, k)]) > _NONE).any()]
            for x in by or acts[k] * (not alone):  # of the product, those turning its forms
                its |= {*row[lead & (abs(self.moves[:, seen(x, k)].sum(1)) > _NONE) & (
                    not ends(x, k) or abs(self.net[:, made].sum(1)) <= _NONE)]}
            if not alone or not ((own[:, self.took] < 0).any() or any(
                    (own[:, of].sum(1) < -_NONE).any() for of in through)):
                for of in (seen(t, k) for t in takes[k] if not ends(t, k)):
                    more, on = self.moves[:, of].sum(1), (self.moves[:, of] > _NONE).any(1)
                    if alone:
                        its |= {*row[fore & (more > _NONE)]}
                    else:
                        its |= {*row[(more > _NONE) | first & on & (abs(more) <= _NONE)]}
                        its |= {*row[more < -_NONE]} - self.steps
            after.append(its - {-1, k})
        # Those each hands anything to, and those changing what the reaction makes.
        to = [{k for k in range(self.n) if any((abs(self.moves[np.isin(row, [
            *self.round[j]])][:, seen(x, k)]) > _NONE).any() for x in [*acts[k], *takes[k]])}
            for j in range(self.n)]
        gets = {k for k in range(self.n) if k in self.steps or (
            abs(self.net[row == k][:, made].sum(1)) > _NONE).any()}

        @cache
        def reach(k: int, past: frozenset) -> bool:
            """Whether what row ``k`` does gets to the reaction, passing no row twice."""
            past |= self.round[k]
            return bool(self.round[k] & gets) or any(reach(j, past) for j in to[k] - past)

        @cache
        def way(k: int, past: frozenset = frozenset()) -> set[int]:
            """The rows on the ways from row ``k``, each stood for by the one before it, on to the
            reaction, if to that (else :meth:`drives` tells)."""
            on = set(self.round[k] if reach(k, past) or not reach(k, frozenset()) else ())
            past |= self.round[k]
            return on.union(*(way(j, past) for j in range(self.n)
                              if after[j] & self.round[k] and j not in past))

        rows, passes = set(), cache(self.pass_on)
        for x in xs:
            # What only goes round is one amount, whatever form of it is read, but no enzyme it
            # holds; what the reaction takes is none of what is made of it.
            its = of = self.forms(x)
            its = its | {i for w in self._rounds() if w[[*of]].any() for i in np.nonzero(w)[0]}
            made_of = self.becomes(x)
            if self.took[[*of]].any():
                made_of -= {*np.nonzero(made)[0].tolist()}
            for some, one in ((its, of), (made_of, made_of)):
                led = set()
                for k in range(self.n):
                    its = [y for y in acts[k] or takes[k] if self.forms(y, k) & (
                        one if self.enzyme[k] and not subjects[k] else some)]
                    if acts[k] and not any(passes(k, y) for y in its) and any(
                            passes(k, y) for y in acts[k]):
                        continue
                    for y in its:
                        # What makes what is read as it acts there it does not stand for.
                        but = set() if ends(y, k) else {j for j in {*row[
                            self.moves[:, seen(y, k)].sum(1) > _NONE]} if j >= 0 and acts[j]}
                        led |= way(k) - (but - self.round[k])
                if led:
                    break
            rows |= led
        return rows

    def _turn_over(self) -> None:
        """Reads each reaction beside the steps' that turns an enzyme between its forms
        (:meth:`_enzymes`) as all of each turnover it is of, as one row catalysed by it would be
        (`CKM + PCR + ADP -> CX`, `CX -> CKM + CRE + ATP` as `PCR + ADP -> CRE + ATP by CKM`), and
        one of none (`CX -> CKM + PCR + ADP`) as changing nothing; one only losing a form is of
        its rows. Of the enzyme, others see the one form they share, used up or given back
        (``moves``)."""
        at: dict[int, list] = {r: [] for r in range(len(self.net))}
        moves = self.net.copy()
        #: Of each enzyme, the steps' too, that anything else makes or removes in one form, and
        #: binds things as it.
        self.freed: list[tuple[np.ndarray, np.ndarray]] = []
        some = (self.net[self.own] != 0).any(0) & ~self.took & ~np.any(self.goals, 0)
        steps = _kept(self.net[self.own][:, some]) @ np.eye(len(some))[some]
        for weighs, shared in [*((w, set()) for w in steps), *self._enzymes()]:
            held = weighs > 0
            kept = abs(self.net @ weighs) <= _NONE
            free = held & (self.net[self.on & ~kept] != 0).any(0)
            bound = self.net[self.on & kept & (self.net[:, free] < 0).any(1)]
            if free.sum() == 1 and (bound[:, ~held] < 0).any(1).all():
                self.freed.append((weighs, free))
            if shared == set():  # the steps' own turns are read as they are
                continue
            its = self.on & kept & (self.net[:, held] != 0).any(1)
            if some := self._turns(its, held):
                lost = self.on & (self.net <= 0).all(1) & (self.takes[:, ~held] == 0).all(1)
                rows = frozenset((self.row[its | lost] % self.n).tolist())
                for j in rows:
                    self.round[j] |= rows
                    self.enzyme[j] |= {*np.nonzero(held)[0].tolist()}
                for r in np.nonzero(its)[0]:
                    moves[r] = 0 * moves[r]
                    if shared is not None:
                        moves[r, shared] = self.net[r, shared] or (
                            self.net[r].clip(0) @ weighs / weighs[shared])
                    at[r] += [(on / on[r] @ self.net, rows) for on in some if on[r]] or [
                        (0 * self.net[r], rows)]
        its = [(r, *of) for r, ways in at.items() for of in ways or [(self.net[r], frozenset())]]
        #: Whether each reaction is catalysed, by what it leaves as it was or an enzyme it turns.
        self.catalysed = np.array([bool(rows or self.kept[self.way[r]]) for r, _, rows in its])
        #: The forms of any enzyme that a row with none of its own turns (not COA's, of ACSL1's and
        #: ACOT7's), and what each changes for others to take, those too.
        self.turned = np.isin(np.arange(len(self.species)), [*set().union(*(
            self.enzyme[k % self.n] for k, w in zip(self.row, self.way) if not self.kept[w]))])
        self.moves = np.array([net + moves[r] * (len(rows) > 0) for r, net, rows in its])
        of = [r for r, *_ in its]
        for name in "takes row on own".split():
            setattr(self, name, getattr(self, name)[of])
        self.net = np.array([net for _, net, _ in its])

    def _doing(self, rows: set[int], change: np.ndarray) -> bool:
        """Whether the ``rows`` alone make the ``change``."""
        net = self.net[self.on & np.isin(self.row, [*rows])]
        return len(net) > 0 and _solved(np.ones(len(net)), A_eq=net.T, b_eq=change) is not None

    def _turns(self, its: np.ndarray, held: np.ndarray) -> list[np.ndarray]:
        """How often each of the reactions ``its`` turns to leave all that is ``held`` as it was,
        each way that changes something its rows but one do not alone (not DEC's, holding the XIAP
        that HTRA2 turns to XC, held or not)."""
        out = []
        for mode in self._modes(self.net[its], held):
            on = np.zeros(len(self.net))
            on[its] = mode
            rows, change = {*self.row[on > 0].tolist()}, on @ self.net
            if (abs(change) > _NONE).any() and not any(self._doing(rows - {j}, change)
                                                       for j in rows):
                out.append(on)
        return out

    def _enzymes(self) -> list[tuple[np.ndarray, int | None]]:
        """How much of each enzyme that rows beside the steps bring back as it was is in each of
        the forms they turn it through, all of it from one into the next, and the one of these
        that anything else acts by or turns, if any: not two, nor one the reaction holds."""
        beside, out = self.on & ~self.own, {}
        some = ~(self.made | self.took | (self.takes[self.own] > 0).any(0))
        between = some & self._between(self.net[beside])
        for x in np.nonzero(some & (self.net[beside] < 0).any(0))[0]:
            held = np.arange(len(between)) == x
            held |= between & self._turned_into(held, self.net[beside])
            for net in (self.net[on > 0] for on in self._turns(beside, held)):
                if not (net[:, x] < 0).any():
                    continue
                forms = np.nonzero(held & (net != 0).any(0))[0]
                of = _solved(np.ones(len(forms)), A_eq=net[:, forms], b_eq=np.zeros(len(net)),
                             bounds=[(int(y == x), None) for y in forms])
                if of is None:
                    continue
                weighs = np.zeros(len(held))
                weighs[forms] = of / of[of > _NONE].min()
                other = self.on & ((abs(self.net @ weighs) > _NONE) | (
                    self.net[:, weighs > 0] == 0).all(1))
                shared = np.nonzero((weighs > 0) & (self.takes[other] > 0).any(0))[0].tolist()
                if len(shared) < 2:
                    out[weighs.tobytes()] = weighs, next(iter(shared), None)
        return [*out.values()]


def _bonded(side) -> set[tuple[str, str]]:
    """The sites the complexes of ``side``, a rule's or a list, write bound."""
    return {(mp.monomer.name, site) for cp in getattr(side, "complex_patterns", side)
            if cp is not None for mp in cp.monomer_patterns
            for site, value in mp.site_conditions.items()
            if _split(value)[1] not in (None, pysb.WILD)}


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
    from .mechanisms import REGISTRY, Binding, _emit

    try:
        _, (emission,), *_ = _emit([Binding(prefix, (stmt,), policy)], {},
                                   REGISTRY if library is None else library)
    except MechanismError:
        return ()
    return emission.rules


def _chained(over: tuple[Statement, ...]) -> tuple[Statement, ...]:
    """``over`` as the chain reads it, each molecule as its row writes it, an enzyme or a controller
    too: RAF's phosphorylation drives MEK's step where that writes ``MEK{pS218}``, AKT's no
    ``FOXO{@nucleus}``. Activity alone is read unwritten: a subject whose activity another row
    turns acts active (``EGF activates EGFR``), as does a molecule made new that the rows only turn
    off (``XIAP inhibits CASP3``)."""
    from .constraints import _subjects
    from .mechanisms import _facets, _molecules, _turns
    from .statements import name_key

    turns = [_turns(s) for s in over]
    writes = []
    for j, row in enumerate(over):
        taken, given = taken_and_made(row)
        new, subjects = [m for m, e in given if e > 0], _subjects(row)
        for t in _molecules(taken):  # one more of what it takes is new, too
            back = min((m for m in new if m.name == t.name), default=None,
                       key=lambda m: name_key(m) != name_key(t))
            new = [m for m in new if m is not back]
            subjects += [back] * any(name_key(x) == name_key(t) for x in subjects)
        for agent in row.real_agent_list():
            name, stated = agent.name, _facets(agent)
            if any(agent is m for m in new):  # active, where the rows only turn it off
                given = {(k, v) for its in turns for k, v in its.get(name, {}).items()
                         if k[0] == "activity" and k not in stated}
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
        BASAL, INDRA_DEFAULT, MASS_ACTION, REGISTRY, Binding, _emit, _state_unwritten, named_agents,
        refuse_shared_site,
    )

    binding = JOIN.join(rows)
    for a in (a for s in over for a in named_agents(s)):
        refuse_shared_site(a)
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
        built.append(Binding(rows[i], (s,), policy))
    model, emissions, *_ = _emit(built, {}, {(type(b.claim).__name__, b.policy): _own_rules(
        REGISTRY[type(b.claim).__name__, b.policy]) for b in built})
    _whole(model, over, emissions)
    for rule in (r for s, e in zip(over, emissions) if isinstance(
            s, (Conversion, PopulationTransition)) for r in e.rules):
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
    for a, b in (pair for s in over for pair in _bound(s.real_agent_list())):
        ends = [(_n(x.name), get_binding_site_name(y)) for x, y in ((a, b), (b, a))]
        for one, other in (ends, ends[::-1]):
            bonds.setdefault(one, set()).add(other)
    return bonds


def _bound(agents: Iterable[Agent]) -> Iterator[tuple[Agent, Agent]]:
    """Each of ``agents``, and each partner, beside each it is written bound to."""
    for a in agents:
        for b in (b.agent for b in a.bound_conditions if b.is_bound):
            yield a, b
            yield from _bound([b])


def _whole(model: pysb.Model, over: tuple[Statement, ...], emissions: list) -> None:
    """Each bond to any partner written as the partner its row, of ``over``, writes there, in the
    states and bonds it writes (INDRA names one site for BRAF and RAF1), or the one the rules bond
    that site to, where that is one alone: what a row reads a molecule bound to counts too (SC of
    `S{!SC}`), and is left free where the row, no conversion, takes that molecule away."""
    from .mechanisms import _facets, _plain, _with_facets

    def its(a: Agent) -> dict:
        only = _with_facets(Agent(a.name), a, {*_facets(a)})
        only.bound_conditions = a.bound_conditions
        return _plain(get_site_pattern(only))

    bonds = _bonds(model, over)
    written = {rule: {(_n(a.name), get_binding_site_name(b)): (
        (_n(b.name), get_binding_site_name(a)), its(b)) for a, b in _bound(s.real_agent_list())}
        for s, e in zip(over, emissions) for rule in e.rules}

    def whole(cp: pysb.ComplexPattern, mine: dict, added: list) -> pysb.ComplexPattern:
        mps, numbers, held = list(cp.monomer_patterns), count(100), len(cp.monomer_patterns)
        for i, mp in enumerate(mps):  # those added on the way too
            for site, value in mp.site_conditions.items():
                state, bond = _split(value)
                end, stated = mine.get((mp.monomer.name, site), (None, {}))
                ends = {end} if end else bonds.get((mp.monomer.name, site), set())
                if bond is not pysb.ANY or len(ends) != 1:
                    continue
                (name, theirs), n = next(iter(ends)), next(numbers)
                j = next((j for j, other in enumerate(mps) if j != i and other.monomer.name == name
                          and theirs not in other.site_conditions), len(mps))
                if j == len(mps) and i < held:
                    added.append(pysb.ComplexPattern([model.monomers[name](
                        **(stated | {theirs: None}))], None))
                mps[j:j + 1] = [model.monomers[name](**(
                    stated | (mps[j].site_conditions if j < len(mps) else {}) | {theirs: n}))]
                mps[i] = mps[i].monomer(**(mps[i].site_conditions | {
                    site: n if state is None else (state, n)}))
        return pysb.ComplexPattern(mps, cp.compartment)

    for rule in model.rules:
        sides, added = (rule.reactant_pattern, rule.product_pattern), ([], [])
        left, right = ([None if cp is None else whole(cp, written.get(rule.name, {}), new)
                        for cp in side.complex_patterns] for side, new in zip(sides, added))
        if rule.delete_molecules:
            freed = Counter(map(repr, added[0])) - Counter(map(repr, added[1]))
            right += [whole(next(cp for cp in added[0] if repr(cp) == x), written.get(
                rule.name, {}), []) for x in freed.elements()]
        rule.reactant_pattern, rule.product_pattern = map(pysb.ReactionPattern, (left, right))
