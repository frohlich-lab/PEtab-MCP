"""What drives the reaction of a joint binding's rows (:data:`statements.JOIN`), read off the
reaction network of them all, in whatever order they are joined.

Each row is built by mass action (the library's own entry where it has one, else INDRA's default,
else a basal step), and BioNetGen expands them into one network: how much of each form each
reaction takes, and what it changes of each (its column of the stoichiometric matrix). An input is
signed by the way more of it changes the flux of the reaction at steady state, whatever the rates;
one that may change it either way is unsigned (:meth:`Network.sign`). A row has a place there where
turning faster it changes that flux too (:meth:`Network.drives`), and something the rate reads
stands for it (:meth:`Network.standing`)."""

from __future__ import annotations

import math
import pickle
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from copy import deepcopy
from dataclasses import replace
from enum import Flag, auto
from fractions import Fraction
from functools import cache, cached_property, lru_cache, reduce, wraps
from itertools import chain, combinations, count, islice, product
from math import prod
from operator import or_
from typing import NamedTuple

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
from .statements import (
    JOIN, Composed, PopulationTransition, rows_key, taken_and_made,
)

_known: dict[tuple, object] = {}

#: The most species a network is followed with: past it nothing is signed, nor any row refused.
_MOST_SPECIES = 100
#: The most it is expanded to: past it a chain is refused.
_MOST_EXPANDED = 400
#: The most pairs of amounts kept, or of flux modes, combined at once (:func:`_kept`): past it too.
_MOST_PAIRS = 10_000
#: The most there is of one species in such an amount, or one turns in a mode: past it too.
_MOST_TURNS = 1_000_000


def _kept(net: np.ndarray, most: int = _MOST_PAIRS) -> np.ndarray | None:
    """The least ways to add columns of ``net`` up to nothing, one a row: how often each column
    counts, never less than not at all, in the least whole numbers. Any other way is a sum of these,
    and none counts all the columns that another does. Of the changes of a network's reactions they
    are the amounts all of them keep; of these on their side, the elementary flux modes. Line by
    line of ``net``: of the ways so far, those that add up to nothing there too, and of each two of
    unlike sign there the sum that does, but where a third is part of it; the line of the fewest
    such pairs next, whatever order they are in. ``None`` past ``most`` pairs at once."""
    ways, lines = np.eye(net.shape[1], dtype=np.int64), _in_wholes(net)
    while len(lines):
        each = ways @ lines.T
        line = ((each > 0).sum(0) * (each < 0).sum(0)).argmin()
        made, on, lines = each[:, line], (ways > 0).astype(np.float32), np.delete(lines, line, 0)
        up, down = np.nonzero(made > 0)[0], np.nonzero(made < 0)[0]
        if len(up) * len(down) > most or ways.max(initial=0) > _MOST_TURNS:
            return None
        i, j = (x.ravel() for x in np.meshgrid(up, down))
        alone = ((1 - np.maximum(on[i], on[j])) @ on.T == 0).sum(1) == 2
        i, j = i[alone], j[alone]
        ways = np.vstack([ways[made == 0], made[i, None] * ways[j] - made[j, None] * ways[i]])
        ways //= np.gcd.reduce(ways, axis=1, keepdims=True)
    return ways[np.unique(ways > 0, axis=0, return_index=True)[1]]


def _in_wholes(x: np.ndarray) -> np.ndarray:
    """``x`` in the least whole numbers, all of it so many times over."""
    x = x * math.lcm(*(Fraction(v).limit_denominator(_PARTS).denominator for v in np.unique(x)))
    x = x.round().astype(np.int64)
    return x // max(np.gcd.reduce(x, axis=None), 1)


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

    def then(self, other: Effect) -> Effect:
        """What something does that does this to what does the ``other``."""
        if not (self and other):
            return Effect.NONE
        return Effect.EITHER if None in (self.sign, other.sign) else (
            Effect.RAISES if self is other else Effect.LOWERS)

    @classmethod
    def of(cls, terms: dict[int, int] | None) -> Effect:
        """That of a change of these ``terms`` (:func:`_determinant`)."""
        return cls.UNSOLVED if terms is None else reduce(
            or_, {cls.RAISES if v > 0 else cls.LOWERS for v in terms.values()}, cls.NONE)


#: The most terms a determinant is followed with at once, some 300 bytes each: past it an effect is
#: not worked out.
_MOST_TERMS = 250_000
#: How many bits of a product say how often it holds each amount, the lowest how many slow flows
#: (:func:`_determinant`).
_BITS = 10
_SLOW = (1 << _BITS) - 1
#: A prime: a number that is no multiple of it is not 0 (:func:`_vanishes`).
_PRIME = (1 << 31) - 61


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
    each amount, so that one of two is their sum; those of more slow flows than another, or than
    ``slow``, are let go. Column by column, over the rows used, like terms added up at each: next
    the one that adds the fewest rows, a row no later one has used by then."""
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
    out = terms.get(every, {})
    few = min((by & _SLOW for by in out), default=0)
    return {by: v for by, v in out.items() if by & _SLOW == few}


@lru_cache(100_000)
def _worth(by: int) -> int:
    """What is left of the product ``by`` over :data:`_PRIME` where each amount is some power
    of 3."""
    return pow(3, by, _PRIME)


def _vanishes(does: np.ndarray, takes: np.ndarray, rates: list[dict[int, int]], slow: int = 0
              ) -> bool:
    """Whether :func:`_determinant` of these has no terms, told with each amount some power of 3,
    by what is left over :data:`_PRIME`: eliminated as the slow flows are each of as many numbers
    as tell a polynomial in them, of which the ``slow`` + 1 lowest coefficients are then 0."""
    does, takes, n = _integral(does) % _PRIME, _integral(takes) % _PRIME, takes.shape[1]
    each = np.zeros((n, n, 2), object)
    for r, of in enumerate(rates):
        for by, v in of.items():
            each[:, :, by & _SLOW] += np.outer(does[r] * (v * _worth(by) % _PRIME), takes[r])
    still, slows = (np.array(each[:, :, i] % _PRIME, np.int64) for i in range(2))
    at = np.arange(1 + min(n, int((slows != 0).any(0).sum())))
    its, of, every = (still + at[:, None, None] * slows) % _PRIME, np.ones(len(at), np.int64), at
    for k in range(n):
        first = k + (its[:, k:, k] != 0).argmax(1)
        its[every, k], its[every, first] = its[every, first], its[every, k]
        of = of * np.where(first == k, 1, -1) * its[:, k, k] % _PRIME
        by = np.array([pow(int(v), -1, _PRIME) if v else 0 for v in its[:, k, k]], np.int64)
        its[:, k + 1:] = (its[:, k + 1:] - (its[:, k + 1:, k] * by[:, None] % _PRIME)[
            :, :, None] * its[:, None, k] % _PRIME) % _PRIME
    # Newton's differences, then its coefficients, the lowest first.
    left = [int(v) for v in of]
    for i in range(1, len(left)):
        for j in range(len(left) - 1, i - 1, -1):
            left[j] = (left[j] - left[j - 1]) * pow(i, -1, _PRIME) % _PRIME
    terms = [0]
    for i in range(len(left) - 1, -1, -1):
        terms = [(a - i * b) % _PRIME for a, b in zip([0, *terms], [*terms, 0])]
        terms[0] = (terms[0] + left[i]) % _PRIME
    return not any(terms[:slow + 1])


def _stable(does: np.ndarray, takes: np.ndarray, rates: list[dict[int, int]], slow: int
            ) -> Effect:
    """The effect, wherever the steady state is stable, of a change with terms of both signs, told
    as :func:`_determinant` takes it: what it is over, the ``whole`` of all but the last row and
    column, is positive there, though not each of its terms where something may run away. How fast
    the reactions that do one thing run is made one more amount. Where with that held nothing may
    run away, all terms of the ``rest`` being positive, what the input does then (``held``) and what
    it does through it (``to``, then ``on``) tell the change, if both go one way: ``change * rest =
    held * whole + to * on`` (Jacobi's identity)."""
    whole = Effect.of(_determinant(does[:, :-1], takes[:, :-1], rates, slow))
    if whole is not Effect.EITHER:
        return Effect.EITHER | whole
    does, n, alike = _integral(does), does.shape[1], {}
    for r, its in enumerate(does):  # how often each does what it does, but what flows ever slower
        if (often := math.gcd(*its)) and takes[r, :-1].any() and not any(
                by & _SLOW for by in rates[r]):
            alike.setdefault(tuple(its // often), {})[r] = often
    *amounts, input_, speed = range(n + 1)
    takes, rates = np.pad(takes, (0, 1)), [*rates, {0: 1}]
    takes[-1, speed] = 1
    for one, its in alike.items():
        made = np.pad(does, (0, 1))
        made[-1] = [*one, -1]
        made[[*its]] = 0
        made[[*its], speed] = [*its.values()]

        def told(of: list[int], by: list[int]) -> Effect:
            return Effect.of(_determinant(
                made[:, amounts + of], takes[:, amounts + by], rates, slow))

        if told([], []) is Effect.RAISES:
            held, to, on = told([input_], [input_]), told([speed], [input_]), told(
                [input_], [speed])
            if (effect := held | to.then(on)).sign:
                return effect
    return Effect.EITHER


#: What rounding leaves of a change: each is whole numbers times fractions of at most
#: :data:`_PARTS` parts (:func:`_solved`), so far less than any it is.
_NONE = 1e-9
_PARTS = 10_000


def _solved(cost: np.ndarray, *then: np.ndarray, **given) -> np.ndarray | None:
    """What solves the linear program ``given`` at the least ``cost``, and of these the least of
    each ``then``, any that is nothing or one before it left out, as the fractions they are;
    ``None`` where nothing does."""
    cost, *then = {c.tobytes(): c for c in (cost, *then) if c.any()}.values() or [cost]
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

    @staticmethod
    def _to_these(ends: np.ndarray, net: np.ndarray, takes: np.ndarray) -> np.ndarray:
        """The species ``ends``, and all that the changes ``net``, taking ``takes``, make them of,
        or by."""
        uses = (takes > 0) | (net < 0)
        while (more := ends | uses[(net[:, ends] > 0).any(1)].any(0)).sum() > ends.sum():
            ends = more
        return ends

    def _balance(self, net: np.ndarray) -> np.ndarray:
        """:func:`_kept` of ``net``, refused where there is too much of it to follow."""
        if (ways := _kept(net)) is None:
            self.refuse_large()
        return ways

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
        every, needs = {*range(self.n)}, cache(lambda k: self.needed(taken, k, steps))
        joins = {*self.row[self._joins()].tolist()}
        use = np.nonzero(self.on & (self.row < self.n) & self.net.any(1))[0]
        net, at = np.unique(self.net[use], axis=0, return_inverse=True)
        of = [{*self.row[use[at == x]].tolist()} for x in range(len(net))]
        # Nothing, made into something and back, for the rows beside the steps.
        none = np.array([(c.min() < 0) * 1 - (c.max() > 0) * 1 if not its <= steps else 0
                         for c, its in zip(net, of)])
        both = np.column_stack([net, none])
        rings, beside_ = set(), np.array([not its <= steps for its in of])
        for mode in self._balance(net[:, self._handed(net)].T):
            rings |= {frozenset(x) for on in self._loops(mode, both, beside_)
                      for x in product(*(of[x] for x in on))}
        rings = {ring for ring in rings if len(ring) > 1}
        for ring in (x for x in rings if not any(least < x for least in rings)):
            need = steps
            for more in (steps, every - ring):  # what they need, and then what any beside it does
                need = need if ring & need else need.union(*map(needs, more))
            for i in ring - need:
                if ring & need or i not in joins or ring <= joins:
                    out.setdefault(i, set()).update(ring & need or ring - {i})
        return out

    def _loops(self, mode: np.ndarray, net: np.ndarray, beside: np.ndarray) -> list[np.ndarray]:
        """The loops of the flux mode ``mode``: its reactions, each changing ``net``, that lead to
        one another and between them leave as it was all that is handed on and those ``beside`` the
        steps change (not Y, of `Y + F -> G + Z`, `G -> F` past `X -> Y`)."""
        on, handed = np.nonzero(mode)[0], self._handed(net)
        leads = _closed((net[on] > 0).astype(np.float32) @ (net[on] < 0).T > 0)
        loops = {tuple(on[leads[i] & leads[:, i]]) for i in np.nonzero(leads.diagonal())[0]}
        return [at for some in loops if not (mode[at := np.array(some)] @ net[at])[
            handed & (net[at[beside[at]]] != 0).any(0)].any()]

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

        def sum_(some: Iterable[int], i: int, but: int = -1) -> np.ndarray | None:
            """How often the rows ``some`` turn, not the reaction ``but``, to add up to ``i``."""
            on = np.nonzero(np.isin(self.row, [*some]) & (self.on | along[i]))[0]
            on = on[on != but]
            got = _solved(np.ones(len(on)), A_eq=self.net[on].T, b_eq=self.net[i],
                          method="highs-ds") if len(on) else None
            if got is None:
                return None
            out = np.zeros(len(self.net))
            out[on] = got
            return out

        def modes(i: int) -> Iterator[np.ndarray]:
            """How often the least sets of rows turn to add up to ``i``, of each the first way that
            is one flux mode, not turned several times."""
            ways: dict[frozenset[int], np.ndarray] = {}

            def by(some: frozenset[int]) -> frozenset[int] | None:
                if (x := sum_(some, i)) is not None:
                    ways[its := frozenset(self.row[x > 0].tolist())] = x
                    return its

            for some in _least(every, by):
                yield from islice((x for x in chain([ways[some]], (sum_(some, i, r) for r in (
                    np.nonzero(ways[some])[0]))) if x is not None and self._one(x) and (
                        x <= _in_wholes(x)).all()), 1)

        flows = {i: [*modes(i)] for i in at if self.net[i].any()}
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
        return _in_wholes(x) @ net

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
                (site, repr(state), site in written.get(name, sites) and (  # to which site of what
                    (species[bond[0]][0], bond[1]) if isinstance(bond, tuple) else repr(bond)))
                for site, (state, bond) in sites.items() if site in written.get(name, sites) or (
                    states and state not in ("active", "inactive")))) for name, _, sites in species]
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
        # Some of a molecule a step makes lost, none gained.
        parts = self.net @ (holds := self._parts())
        its = holds[(self.net[np.isin(self.row, [*steps])] > 0).any(0)].any(0)
        step, last, loses = (np.array([on[x].any() for x in of]) for on in (
            np.isin(self.row, [*steps]), np.isin(self.row, [*self.ending(steps, whole, full)]),
            (parts[:, its] < 0).any(1) & (parts <= 0).all(1)))
        between = (net > 0).any(0) & (net < 0).any(0) & ~has
        new = self._anew(steps)  # by which it makes some of it of nothing
        start = np.eye(len(whole))[between & start & ~self._made_of(
            (whole < 0) | (full[new] > 0).any(0), net)]
        spare = -np.eye(len(whole))[between & self._given_off(
            net, of, {*range(self.n)} - steps)]

        def alike(c: np.ndarray) -> bool:
            return not np.ptp(by := c[has] / whole[has]) and by[0] > 0 and (
                not new.any() or not (c[~has] < 0).any()) and (
                gains.any() or not (c > 0).any())  # but nothing made or lost of something

        def both(c: np.ndarray) -> bool:
            return (c > 0).any() and (c < 0).any()

        def to(on: np.ndarray, ends: np.ndarray) -> set[int]:
            """The reactions ``on`` that lead to the species ``ends``."""
            return {*on[(net[on][:, self._from_these(ends, -net[on])] > 0).any(1)].tolist()}

        def rows(some: Iterable[int]) -> set[int]:
            return {int(j) for x in some for j in self.row[of[x]]}

        as_, ways, found, short = set(), [], [], []
        modes = self._balance(np.vstack([net, start, spare])[:, between].T)
        rounds = [mode > 0 for mode in modes if not mode[len(net):].any()]
        for mode in sorted(modes, key=lambda mode: not mode[len(net) + len(start):].any()):
            drawn, left = (x.any() for x in np.split(mode[len(net):], [len(start)]))
            half = drawn and left and any((x >= (mode > 0))[:len(net)].all() for x in rounds)
            c, on = (mode := mode[:len(net)]) @ net, np.nonzero(mode > 0)[0]
            if half or not c.any() and (net[on] < 0).any(1).all():
                continue  # half a loop, or one
            if alike(c) and not any(less < {*on.tolist()} for less in short):
                as_ |= rows(on)
                if not step[on].any():
                    ways.append(rows(to(on, gains) if gains.any() else on))
                continue
            part, spent = has & (c != 0), (c[gains] < 0).any()
            gives = (c[whole < 0] > 0).any()
            joined = (whole < 0).sum() == 1 and not (c[whole >= 0] > 0).any() and (
                c[gains] >= 0).any()
            if gives and spent and not joined and not (step | loses)[on].any() and (
                    c[~has].any() or np.ptp(c[part] / whole[part])):
                found.append((True, {*on.tolist()}, mode))
            uses = (c < 0) & self._from_these(gains, -net[on])  # to make that, no drain's INH
            # What the reaction takes, made into some of what it makes, a step doing the rest.
            beside, its = ((mode * by) @ net for by in (~step, step))
            some = its.any() and (beside[whole < 0] < 0).any() and not (
                its[whole < 0] < 0).any() and (beside[(net[step] > 0).any(0)] > 0).any(
                ) and (c[gains] > 0).any() and not (c[gains] > 0).all()
            if gives or gains.any() and not (
                    (uses.any() or not (whole < 0).any()) and (c[gains] > 0).any()
                    ) or not some and both(c[part]) and not np.ptp(
                    c[part] / whole[part]) and both(
                    whole[has & ~part]) and (
                    both(c[~has]) or both(((mode * step) @ net)[~part])):
                continue
            if not some and not (beside[gains] > 0).any() and not (
                    c[whole >= 0] < 0).any() and ((c < 0).any() if gains.any() else (
                        net[on] < 0).any(1).all()) or not gains.any() and not (
                    last[on].any() or (c[has] < 0).any()):
                continue  # feeding a step, or doing none of what the reaction does
            found.append((False, to(on, gains if gains.any() else between & (
                net[on][last[on]] < 0).any(0)), mode))
            if left:
                short.append({*on.tolist()})
        through = set().union(*(way for way in ways if not any(less < way for less in ways)))
        return through, [(back, rows(some) - (set() if back else as_), sum(
            mode[x] * self.net[of[x][0]] for x in np.nonzero(mode > 0)[0])
            / min(mode[mode > 0])) for back, some, mode in found]

    def _anew(self, steps: Iterable[int]) -> np.ndarray:
        """The reactions by which the rows ``steps`` make anything of nothing between them (C, by `F
        + G -> FG`, `FG -> F + G + C`): those of each flux mode that does, all they make given
        off."""
        own = np.isin(self.row, [*steps]) & self.on
        out, net = own & (self.net >= 0).all(1), self.net[own]
        most = _solved(-net.sum(1), A_ub=-net.T, b_ub=np.zeros(net.shape[1]), bounds=(0, 1)
                       ) if (net @ [len(x) or 1 for x in self.species] > 0).any() else None
        if most is not None and (most @ net > _NONE).any():
            off = -np.eye(net.shape[1])[(net > 0).any(0)]
            modes = self._balance(np.vstack([net, off]).T) > 0
            out[own] |= modes[modes[:, len(net):].any(1), :len(net)].any(0)
        return out

    def _round(self, turns: np.ndarray) -> np.ndarray:
        """The species the reactions that turn lead back to themselves."""
        net = self.net[turns > 0]
        return _closed((net < 0).T.astype(np.float32) @ (net > 0) > 0).diagonal()

    def making(self, of: Iterable[int], k: int) -> bool:
        """Whether row ``k`` makes one of the species ``of``."""
        return bool((self.net[(self.row % self.n == k) & self.on][:, [*of]] > 0).any())

    def _first(self, round_: np.ndarray, start: np.ndarray, turning: np.ndarray, took: np.ndarray
               ) -> np.ndarray:
        """Of the species ``round_`` that reactions ``turning`` lead back to themselves, those the
        rest cannot start without: any in the smallest sets of a loop's that set all of it going
        (NAD, not the PYR and NADH made of LAC with it), the reaction taking ``took``."""
        out, turns = np.zeros(len(round_), bool), turning & ~(
            self.takes[:, ~_grown(start | round_, self.net[turning], self.takes[turning])] > 0
            ).any(1)
        net, takes = self.net[turns], self.takes[turns]
        leads = _closed((net < 0).T.astype(np.float32) @ (net > 0) > 0)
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

        def able(some: frozenset[int]) -> frozenset[int] | None:
            low = np.where(there & ~made, -np.inf, 0)
            low[[x - n for x in some if x >= n]] = -np.inf
            turns = self.turns({x for x in some if x < n} | steps | {k}, low, inf, k, spends=~taken)
            if turns is None:
                return None
            drawn = n + np.nonzero(turns @ self.spent < -_NONE)[0]
            return some & {*self.row[turns > 0].tolist(), *drawn.tolist()}

        ways = _least({*range(n), *(n + np.nonzero(there & made)[0]).tolist()} - steps - {k}, able)
        return {x for some in ways for x in some if x < n}

    def _loose(self) -> np.ndarray:
        """The complexes only a binding letting go makes, which is no row's doing (R bound to C
        alone, of ``L binds R``, ``R{!L} binds C``), but what the reaction takes, or a row that
        nothing else can be taken by, and what is made of those."""
        bound = np.array([{(m[0], site) for m in x for site, (_, to) in m[2].items() if to
                           } for x in self.species], object)
        some = np.array([bool(of) and of <= self.binds for of in bound]) & ~self.took
        out, on = some & False, self.on
        while (more := some & ~(self.net[on] > 0).any(0)).sum() > out.sum():
            out, on = more, on & ~(self.takes[:, more] > 0).any(1)
        return out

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
                leads = _closed((takes * back > 0).T.astype(np.float32) @ (net * back > 0) > 0)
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
        way round). Of each way, how often each species holds each complex it takes (``held``), and
        which of these it leaves as they are, its catalysts (``kept``)."""
        model, n = self.model, len(self.species)
        if not model.reactions:
            raise MechanismError(f"binding {self.prefix!r}: none of its rows changes anything")
        order = {rule.name: i for i, rule in enumerate(model.rules)}  # not BioNetGen's listing's
        ways = {way: i for i, way in enumerate(sorted(
            {(r["rule"][0], r["reverse"][0]) for r in model.reactions},
            key=lambda way: (order[way[0]], way[1])))}
        self.takes, made = np.zeros((2, len(model.reactions), n))
        self.way = np.array([ways[r["rule"][0], r["reverse"][0]] for r in model.reactions], int)
        sides = [(r.product_pattern, r.reactant_pattern)[::1 if back else -1]
                 for name, back in ways for r in [model.rules[name]]]
        self.held = [[self._holding(cp) for cp in taken.complex_patterns if cp is not None]
                     for taken, _ in sides]
        self.kept = [[n for n, cp in enumerate(taken) if taken[:n].count(cp) < made.count(cp)]
                     for taken, made in ([[str(cp) for cp in side.complex_patterns
                                           if cp is not None] for side in two] for two in sides)]
        self.scale = np.array([float(r["rate"].as_coeff_Mul()[0]) for r in model.reactions])
        alike: dict[tuple, list[int]] = {}  # one way on the same species, making different ones
        for i, r in enumerate(model.reactions):
            alike.setdefault((self.way[i], *sorted(r["reactants"])), []).append(i)
            np.add.at(self.takes[i], list(r["reactants"]), 1)
            np.add.at(made[i], list(r["products"]), 1)
        for (_, *xs), on in alike.items():
            self.scale[on] *= _times(self.held[self.way[on[0]]], xs) / self.scale[on].sum()
        self.net = made - self.takes
        #: ``net``, a catalyst used up.
        self.spent = self.net - ((self.takes > 0) & (made > 0))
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
    while ((more := leads | (leads @ leads.astype(np.float32) > 0)) != leads).any():
        leads = more
    return leads


def _times(held: list[np.ndarray], xs: Sequence[int]) -> float:
    """In how many ways the complexes ``held`` take the species ``xs``, in any order."""
    ways = {(): 1.0}
    for of in held:
        ways = {(*order, x): times * float(of[x]) for order, times in ways.items()
                for x in {*xs} if of[x] and order.count(x) < xs.count(x)}
    return sum(ways.values())


def _least(every: Iterable[int], able: Callable[[frozenset[int]], frozenset[int] | None]
           ) -> list[frozenset[int]]:
    """The least sets of ``every`` that are ``able``, as any with more of them is. Of a set that is,
    it gives the part it is by, and is then asked of no other that holds this; of one that is not,
    nothing, and then of no part of it."""
    found: list[frozenset[int]] = []
    seen: set[frozenset[int]] = set()
    by: list[frozenset[int]] = []
    short: list[frozenset[int]] = []

    def does(some: frozenset[int]) -> bool:
        if not any(x <= some for x in by) and not any(some <= x for x in short):
            short.append(some) if (its := able(some)) is None else by.append(its)
        return any(x <= some for x in by)

    def go(some: frozenset[int]) -> None:
        if some in seen:
            return
        seen.add(some)
        if (one := next((x for x in found if x <= some), None)) is None:
            if not does(some):
                return
            one = some
            for i in sorted(some, reverse=True):
                one = one - {i} if does(some - {i}) and does(one - {i}) else one
            found.append(one)
        for i in sorted(one):
            go(some - {i})

    go(frozenset(every))
    return found


class Given(NamedTuple):
    """What of a network's species is given (:meth:`Network.given`)."""
    #: Each amount held, as how much of it each species holds, and the species that comes in, or
    #: goes, for it to stay.
    amounts: np.ndarray
    at: list[int]
    #: Each other species coming in with one of these, and that, always so many of it for each.
    also: list[tuple[int, int]]
    #: The species each stands with, whose share of the two never changes.
    one: np.ndarray

    @property
    def comes(self) -> np.ndarray:
        """The species that come in, or go, for what is given to stay."""
        return np.isin(self.one, [*self.at, *(i for i, _ in self.also)])


def _remembered(answer: Callable) -> Callable:
    """The method ``answer`` of a :class:`Flow`, worked out once for what it is asked."""
    @wraps(answer)
    def kept(self: Flow, *asked, **given):
        key = pickle.dumps((answer.__name__, asked, given))
        if key not in self.known:
            self.known[key] = answer(self, *asked, **given)
        return self.known[key]
    return kept


class Flow:
    """The reactions of a chain's rows as they run, by mass action, each as BioNetGen writes it and
    never backward, and what changes the flux of the reaction they are at steady state."""

    def __init__(self, of: Network, on: np.ndarray):
        #: What each reaction ``on`` of the network ``of`` changes of each species, and takes; the
        #: way it runs, and how fast beside others of that; and its row.
        self.net, self.takes, self.way, self.scale, self.row = (
            x[on] for x in (of.net, of.takes, of.way, of.scale, of.row))
        self.n, self.took, self.start, self.products = of.n, of.took, of.start, of.products
        self._balance, self._smallest = of._balance, of._smallest
        #: What the reaction makes, and what any reaction changes.
        self.made, self.moved = np.any([w > 0 for w in self.products], 0), (self.net != 0).any(0)
        #: What it was asked, and the answers (:func:`_remembered`).
        self.known: dict[bytes, object] = {}

    def flux(self, *asked, **given) -> Effect:
        """What more of an input, or rows turning faster, does to a flux (:meth:`_terms`)."""
        terms = self._terms(*asked, **given)
        effect = Effect.of(_determinant(*terms))
        return _stable(*terms) if effect is Effect.EITHER else effect

    @_remembered
    def moves(self, *asked, **given) -> bool:
        """Whether that does anything to it, each amount some power of 3."""
        return not _vanishes(*self._terms(*asked, **given))

    def turned_by(self, rows: set[int], held: bool = False) -> bool:
        """Whether the ``rows`` turning faster changes the flux of the reaction, or would with how
        much there is of each form of what the rows only turn round ``held``."""
        return len(self.net) > 0 and any(self.moves(
            None, rows, w, held=self.kept & held) for w in self.limiting())

    def leads(self, row: int, given: Given) -> bool:
        """Whether how fast the ``row`` turns leads to how much the reaction makes, by any path:
        each from what a reaction takes to what it changes, but to nothing that is ``given``."""
        return any(len(does[0]) > 1 or (does * turns)[:, -1].any()
                   for w in self.products for does, turns, *_ in [
            self._terms(None, {row}, w, given=given)])

    def alike(self, on: np.ndarray, to: np.ndarray) -> bool:
        """Whether the reactions ``on`` turn the species each as they do those they swap ``to``, by
        the same catalysts."""
        net = self.net[on] + 0.
        by = self.takes[on] + np.minimum(net, 0)
        return Counter(self._told(on, net, by)) == Counter(self._told(on, net[:, to], by))

    def _told(self, on: np.ndarray, *of: np.ndarray) -> Iterator[tuple]:
        """The way and speed of each reaction ``on``, with its row in each matrix ``of``."""
        return zip(self.way[on].tolist(), self.scale[on].round(9).tolist(),
                   *(map(bytes, x) for x in of))

    def settled(self, forms: list[int] | None, rows: set[int] | None, goal: np.ndarray,
                given: Given | None = None, **more) -> Effect:
        """As :meth:`flux`, of the steady states where ``goal`` flows out the slowest alone, its
        terms those in how fast the reactions run there (:meth:`_running`)."""
        if (ways := self._running(goal, given)) is None:
            return Effect.UNSOLVED
        there = np.array([len(of) > 0 for of in ways[1]])
        if not there[goal > 0].any():
            return Effect.NONE
        return Effect.of(_determinant(*self._terms(
            forms, rows, goal, held=~there, ways=ways, given=given, **more)))

    @_remembered
    def _running(self, goal: np.ndarray, given: Given | None = None
                 ) -> tuple[list[dict[int, int]], ...] | None:
        """How fast each reaction runs, and how much there is of each species, at the steady states
        where ``goal`` flows out the slowest alone, each a sum of the ways they may run at once,
        each of these some positive amount; ``None`` where they are too many."""
        net, shed = self.net, self.sheds
        n, rounds = net.shape[1], np.array(self.rounds).reshape(-1, net.shape[1])
        free = ~self._at(given)
        moved, ways_out = self.moved & free, ((rounds > 0).any(0) | self.stays) & free
        fed, goes = self.fed & moved & ~self.kept, np.nonzero(ways_out)[0]
        # What each reaction, inflow and form flowing out as another (what it sheds) makes of each.
        comes = np.eye(n)[free & given.comes if given else free & ~free]
        makes = np.vstack([net, np.eye(n)[fed], comes, -comes, *(
            shed[shed[:, i] < 0].sum(0, keepdims=True) for i in goes)]) * self.moved
        least = np.hstack([makes[:, moved & ~ways_out],
                           makes @ (np.array(self.products) - goal).T]).T
        least = least[(least < -_NONE).any(1)]
        ways = _kept(np.vstack([np.hstack([least, -np.eye(len(least))]), np.hstack(
            [makes[:, goes].T, np.zeros((len(goes), len(least)))])]), 400)
        if ways is None:
            return None
        ways = ways[:, :len(makes)]
        amount = np.where(ways_out, 0, ways @ makes)
        amount[:, goes] = ways[:, len(makes) - len(goes):]
        its = _integral(np.hstack([ways[:, :len(net)], amount]))
        its = [{1 << _BITS * i: v for i, v in enumerate(of, 1) if v} for of in its.T]
        for i, x in enumerate(np.nonzero(~free)[0], len(ways) + 1):  # as much as is given
            its[len(net) + x] = {1 << _BITS * i: 1}
        return its[:len(net)], its[len(net):]

    def _terms(self, forms: Iterable[int] | None, rows: set[int] | None, goal: np.ndarray,
               seen: Iterable[int] = (), spent: np.ndarray | None = None,
               back: np.ndarray | None = None, held: np.ndarray | None = None,
               ways: tuple[list[dict[int, int]], ...] | None = None,
               given: Given | None = None, more: int | None = None) -> tuple:
        """The matrix (as :func:`_determinant` takes it) whose determinant, over that of all but its
        last row and column, positive at any steady state that lasts, is the change of how much of
        ``goal`` flows out, or of how much there is of the species ``seen`` in all, with more of
        the ``forms``, or with the ``rows`` turning faster, given ``back`` what they use up of
        these, and the species ``held`` as they are, counting what the rows use up of the forms only
        where ``spent`` (Cramer's rule). Its rows are how fast each species between is used up, and
        what is asked of; its columns how much there is of each of these, and the input. Each
        reaction runs at a constant times the amounts it takes, or as fast as ``ways`` says
        (:meth:`_running`). What goes round flows in and out ever slower: only the terms with one
        such flow for each amount kept count. Of what is ``given``, each amount stays as it is, or
        the one numbered ``more`` is the input: what of it comes in from outside is what it takes
        for that, each form of it always in the same share, and what of a product does so goes to
        what flows out."""
        net, takes, way, scale, row = self.net, self.takes, self.way, self.scale, self.row
        (m, n), shed, eye = net.shape, self.sheds, np.eye(net.shape[1])
        given = given or Given(eye[:0], [], [], np.arange(n))
        at, to = self._at(given), eye[given.one]
        rounds, leaves = np.array(self.rounds).reshape(-1, n), ~self.stays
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
        moved = ((self.moved | at) & (True if held is None else ~held)) @ to > 0
        seen = np.isin(np.arange(n), [*seen])
        its = np.array([rows is None or j % self.n in rows for j in row])
        # What the input adds to: what that changes, and of the goal, how often, and how fast.
        adds = [] if forms is not None or more is not None else [
            (net[r] if back is None else np.where(back, net[r].clip(0), net[r]), 0, 1, runs[r])
            for r in np.nonzero(its)[0]]
        uses = []
        for x in forms or []:
            by = each[x] if len(forms) > 1 else 0  # of several forms, as much of each
            if rows is None and moved[given.one[x]] and spent.all():  # an inflow, none of the goal
                adds.append((eye[x], -goal[x], 1, {each[n + x] + slow[x]: 1}))
                continue
            if rows is None:  # as much less of the rest of what is given of it
                fast = {of - by: v for of, v in amounts[x].items()}
                uses += [(of[x] * eye[z], 0 * goal, fast, 1)
                         for of, z in zip(given.amounts, given.at) if of[x]]
            for r in np.nonzero(its & (takes[:, x] > 0))[0]:
                adds.append((np.where((eye[x] > 0) & ~spent[r], net[r].clip(0), net[r]), 0,
                             takes[r, x], {of - by: v for of, v in runs[r].items()}))
        # The reactions, those of ``back`` turning as they did; what the forms held shed; what
        # flows out; what is seen; the amounts given; and the input.
        makes, goes = np.vstack([net, shed]), goal * given.comes
        does = np.vstack([-makes, eye * leaves, 0 * eye, *(-of for of, *_ in adds)]) @ to
        turns = np.vstack([takes * (True if back is None else ~its[:, None]), shed < 0, eye, eye,
                           np.zeros((len(adds), n))])
        rates = [*runs, *(amounts[int(of.argmin())] for of in shed), *flows, *amounts,
                 *(of for *_, of in adds)]
        none = np.zeros(len(makes))
        asked = np.concatenate([makes @ goes, (goal - goes) * leaves, seen, [
            of + by @ goes for by, of, *_ in adds]])
        drive = np.concatenate([none, 0 * goal, 0 * goal, [of for *_, of, _ in adds]])
        # What comes in with what stays as it is, as much as makes up for what that loses.
        last = max(by.bit_length() for of in rates for by in of) // _BITS + 1
        for by_, (x, z) in enumerate(given.also, last):
            on = np.nonzero(does[:len(drive), z])[0]
            does = np.vstack([does, -does[on][:, [z]] * eye[x]])
            turns, drive = np.vstack([turns, turns[on]]), np.append(drive, drive[on])
            asked = np.append(asked, 0 * on)
            rates += [{by + (1 << _BITS * by_): v for by, v in rates[r].items()} for r in on]
        does = does * ~at
        # What is given, used up by all there is of it, and made by the input.
        uses += [(of[x] * eye[z], eye[x], amounts[x], 0) for of, z in zip(given.amounts, given.at)
                 for x in np.nonzero(of)[0]]
        if more is not None:
            uses.append((-eye[given.at[more]], 0 * goal, {0: 1}, 1))
        if uses:
            of, by, fast, one = zip(*uses)
            does, turns, rates = np.vstack([does, of]), np.vstack([turns, by]), [*rates, *fast]
            asked, drive = np.append(asked, 0 * np.array(one)), np.append(drive, one)
        turns = turns @ to
        # The species between: which the input leads to, and lead to what is asked of.
        leads = _closed((turns.T @ (does != 0) > 0) & moved & moved[:, None] | (eye > 0))
        after = leads[(does[drive != 0] != 0).any(0) & moved].any(0)
        on = after & leads[:, (turns[asked != 0] != 0).any(0) & moved].any(1) & moved
        # The fewest of the slow flows a term has: as many as the rest leave the matrix short of.
        speed = np.array([sum(v * _worth(by) / _PRIME for by, v in of.items() if not by & _SLOW)
                          for of in rates])
        few = on.sum() - np.linalg.matrix_rank(does[:, on].T @ (speed[:, None] * turns[:, on]))
        return (np.column_stack([does[:, on], asked]), np.column_stack([turns[:, on], drive]),
                rates, int(few))

    def _at(self, given: Given | None) -> np.ndarray:
        """The species by which what is ``given`` stays as it is."""
        return np.isin(np.arange(self.net.shape[1]), given.at if given else [])

    @_remembered
    def limiting(self, given: Given | None = None) -> list[np.ndarray]:
        """The products that may flow out the slowest: at some steady state slower than each other
        that is not always as fast."""
        net = np.vstack([self.net, self.sheds])
        at = given.comes if given else self.stays & False
        round_ = np.any([self.stays, *self.rounds], 0) & ~at
        fed = self.fed & ~self.kept | at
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

    @property
    def rounds(self) -> list[np.ndarray]:
        """The amounts nothing changes that need no more flowing in, as how much of it each species
        holds: nothing the reaction takes or makes, and every reaction running on with none of them
        flowing (E and ES of ``E + S -> ES``, ``ES -> E + P``; not GSK3B, only ever
        phosphorylated)."""
        return self._steady[0]

    @property
    def fed(self) -> np.ndarray:
        """What flows in: what the reaction takes and the rows start from, but its products and
        what the rows make of these, each in its smallest form, and the rest (BPG and PEP, where
        the ATP they need is made)."""
        return self._steady[1]

    @cached_property
    def _steady(self) -> tuple[list[np.ndarray], np.ndarray]:
        """:attr:`rounds` and :attr:`fed`, both told by the amounts no reaction changes."""
        net, takes, made = self.net, self.takes, self.made
        every = self._amounts(net)
        first, none = (self.took | self.start) & ~made, made & False
        held = np.isin(np.arange(len(made)), [*self.held_by(np.any([none, *self.carried], 0))])
        rest = first & (self.took | ~(net > 0).any(0))
        made = np.any([self._smallest(w > 0) for w in self.products], 0)
        # An amount the rest does not lead to all of is there in what holds nothing else of it, one
        # of fewer forms first: what that leads to the rows make (G6P of ``GLC + ATP -> G6P +
        # ADP``, ``G6P + ADP -> PYR + ATP``).
        for amounts in every, self.carried:
            for n in sorted({int((w > 0).sum()) for w in amounts}):
                there = _grown(rest | made, net, takes)
                rest |= first & ~held & np.any([none, *(
                    w > 0 for w in amounts if (w > 0).sum() == n and w[~there].any())], 0)
        fed = first & ~(_grown(rest | made, net, takes) & ~rest)

        def running(closed: np.ndarray) -> float:
            """How many reactions run, at some steady state with none of ``closed`` flowing."""
            spent, n = np.vstack([-net[:, ~(fed & ~closed)].T, net[:, closed].T]), len(net)
            return _solved(np.repeat([-1., 0.], n), A_ub=np.hstack([spent, spent]),
                           b_ub=np.zeros(len(spent)),
                           bounds=[(0, 1)] * n + [(0, None)] * n)[:n].sum()

        most = running(none)
        closed = [of for of in every if running(of > 0) == most]
        # Together too: those that only stop anything beside each other (CRE and PCR, ATP and ADP,
        # of CKM's and CKB's rows beside ATP1A1's) all flow.
        while len(closed) > 1 and (n := running(np.any(closed, 0))) < most:
            free = [of for i, of in enumerate(closed) if running(
                np.any(closed[:i] + closed[i + 1:], 0)) == n]
            closed = free if len(free) < len(closed) else []
        return closed, fed

    def _turning(self, amount: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What each reaction changes, and its row, those turning a form of the ``amount`` nothing
        makes into one that holds something the other way round too: it holds the same (CS{pS1}, as
        the CS{-pS1} of ``CDC34 + SIC1 -> CS`` that is made of it)."""
        net, row = self.net, self.row
        rest = net[:, ~amount]
        holds = ((net[(rest < 0).any(1) & ~(rest > 0).any(1)] > 0) & amount).any(0)
        back, only = np.zeros(len(net), bool), ~rest.any(1)
        while (new := only & ~back & (net[:, holds] > 0).any(1) & ~(
                net[:, holds] < 0).any(1)).any():
            back, holds = back | new, holds | (net[new] < 0).any(0)
        return np.vstack([net, -net[back]]), np.append(row, row[back])

    def held_by(self, round_: np.ndarray, whole: Iterable[int] = ()) -> dict[int, np.ndarray]:
        """Each form of the amounts ``round_`` that holds something else, and what it is made of:
        the forms of these it goes back to once that is gone, and what it holds (E and S, of the ES
        of ``E + S -> ES``, ``ES -> E + P``)."""
        net, _ = self._turning(round_)
        n = net.shape[1]
        # Each form a reaction alone makes of these amounts, the others it is made of, and whether
        # by taking one on: not in exchange (PCR of ``CRE + ATP -> PCR + ADP``), nor of what the
        # reaction makes where it is made otherwise too (ES of ``E + P -> ES``).
        its = [(x, np.where(np.arange(n) == x, 0, -r / r[x]), on)
               for r in net if ((r > 0) & round_).sum() == 1 and (r[round_] < 0).any()
               for x, on in [(int((r * round_).argmax()), -r[r < 0].sum() > 1)]
               if not (on and (r[~round_] > 0).any() or x in whole)]
        its = [(x, of, on) for x, of, on in its if not of[self.made].any() or all(
            by[self.made].any() for y, by, _ in its if y == x)]
        # What takes such on is free, unless made of what holds some that is not made of it (EAX of
        # ``E + A -> EA``, ``EA -> EAX``, ``EAX + B -> EAB``); so is what is made of that alone.
        full, free, comes = {x for x, _, on in its if on}, np.zeros(n, bool), np.zeros((n, n), bool)
        for r in net:
            if (r[~round_] <= 0).all():
                comes[np.ix_((r > 0) & round_, (r < 0) & round_)] = True
        comes = _closed(comes)
        full |= {*np.nonzero((comes & ~comes.T)[:, [*full]].any(1))[0].tolist()}
        free[[y for _, of, on in its if on for y in np.nonzero(of * round_)[0] if y not in full]
             ] = True
        while more := {x for x, of, _ in its if x not in full and not (
                free[x] or of[round_ & ~free].any())}:
            free[[*more]] = True
        # Each goes back to what it took on, or else is made of, this gone back in turn, where that
        # ever ends.
        made = {x: np.mean(of, 0) for on in (False, True) for x in {x for x, *_ in its} if (
            not free[x] and (of := [of for y, of, by in its if y == x and by == on
                                    and (on or of[[*full]].any())]))}
        eye = np.eye(n)
        goes = eye - [made.get(x, 0 * eye[x]) for x in range(n)]
        leads = _closed(goes < 0)
        ends = np.array([x not in made or np.linalg.matrix_rank(goes[np.ix_(on, on)]) < on.sum()
                         for x in range(n) for on in [leads[x] & leads[:, x] | (eye[x] > 0)]])
        goes[ends] = eye[ends]
        back = np.linalg.solve(goes, np.diag(ends * 1.))
        return {x: back[x] for x in np.nonzero(~ends)[0].tolist()}

    @cached_property
    def kept(self) -> np.ndarray:
        """The forms of what the rows only turn round (:attr:`rounds`)."""
        return np.any([self.took & False, *(w > 0 for w in self.rounds)], 0)

    @cached_property
    def sheds(self) -> np.ndarray:
        """What each form that holds something goes back to once that flows out (:meth:`held_by`):
        what of it the rows only turn round (:attr:`rounds`: X of the SX of ``S + X -> SX``, ``SX ->
        S + X``), or, where an enzyme works by it (:meth:`_works`), all but the enzymes that flow
        out (S of the ES of ``E + S -> ES``, ``ES -> E + P`` beside ``X increases E``)."""
        kept, eye, none = self.kept, np.eye(len(self.took)), self.moved & False
        goes = [(of > 0, self._works(of)) for of in self.carried if (of[~kept] > 0).any()]
        works = np.any([none, *map(self._works, self.rounds), *(on for _, on in goes)], 0)
        enzymes = np.any([none, *(of for of, on in goes if on.any())], 0) & ~kept
        out = [none[:0]]
        for x, made in self.held_by(kept | enzymes).items():
            lost = enzymes if works[x] else ~kept
            if (made >= 0).all() and made[lost].any() and made[~lost].any():
                out.append(np.where(lost, 0, made) - eye[x])
        return np.array(out[1:]).reshape(-1, len(eye))

    def _works(self, amount: np.ndarray) -> np.ndarray:
        """The forms of the ``amount`` a turn of reactions each leaving it as it was goes by, making
        something else, no amount kept, on the way to a product, which no rows of the turn make
        alike of what is free (C of ``A binds B``, ``A -> C``)."""
        held = amount > 0
        net, row = self._turning(held)
        net, row = net[on := abs(net @ amount) <= _NONE], row[on]
        on = Reactions._to_these(self.made, self.net, self.takes) & ~np.any([held, *self.rounds], 0)
        apart = ~(net[:, held] != 0).any(1)

        def alike(turn: np.ndarray) -> bool:
            by = net[apart & np.isin(row, row[turn > 0])]
            return len(by) > 0 and _solved(np.ones(len(by)), A_eq=by.T, b_eq=turn @ net) is not None

        return held & np.any([held & False, *(
            (net[turn > 0] != 0).any(0) for turn in self._balance(net[:, held].T)
            if ((turn @ net)[on] > 0).any() and not alike(turn))], 0)

    def _amounts(self, net: np.ndarray) -> np.ndarray:
        """The amounts no reaction of ``net`` changes, none of what the reaction takes or makes, as
        how much of it each species holds."""
        its = np.nonzero(self.moved & ~self.took & ~self.made)[0]
        return self._balance(net[:, its]) @ np.eye(len(self.took))[its]

    @cached_property
    def carried(self) -> np.ndarray:
        """The amounts (:meth:`_amounts`) that only a row making them, or using them up, by nothing
        but what the reaction takes or makes, changes (E and ES of ``E + S -> ES``, ``ES -> E + P``,
        ``X increases E``, ``ES -> S by U``)."""
        net = self.net
        for x, held in self.held_by((self._amounts(net) > 0).any(0)).items():
            left = net + np.eye(len(held))[x]  # K of EK -> K, beside K + E -> EK: E is lost
            net = net[~((left >= 0) & (left <= held + _NONE)).all(1) | (left <= 0).all(1)
                      | (left >= held - _NONE).all(1)]
        turn = net[:, ~self.took & ~self.made]
        return self._amounts(net[(turn > 0).any(1) & (turn < 0).any(1)])

    @cached_property
    def stays(self) -> np.ndarray:
        """The forms not kept that flow out as what they hold (:attr:`sheds`)."""
        return (self.sheds < 0).any(0) & ~self.kept


class Network(Reactions):
    """The reactions of a chain's rows, asked what drives the reaction they are (see the module
    docstring): as they run (:class:`Flow`), and, in its own arrays, an enzyme that goes round read
    as its rows' catalyst (:meth:`_turn_over`), which row does what."""

    def __init__(self, over: tuple[Statement, ...], rows: list[str], composed: Composed,
                 steps: frozenset[int]):
        vars(self).update(vars(reactions(over, rows)))
        #: The rows by which, with each row, an enzyme comes back as it was, and it with what
        #: carries it on the way (:meth:`_turn_over`).
        self.round, self.enzyme = [{j} for j in range(len(over))], [set() for _ in over]
        self._given: dict[tuple, Given] = {}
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
        self.start = self.present(self.took) & ~self._supplied(took | made)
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

    def fed(self, x: Agent, k: int | None = None, back: Iterable[int] = ()) -> set[int]:
        """The rows but those ``back`` that make more of ``x``, or of what of it row ``k`` takes, in
        any state, none giving it back beside another as it goes round, nor, ``k`` using it up
        beside another, of what only that makes (b's MDM2, of `MDM2 + TP53 -> C`, `C -> MDM2`)."""
        given = (self.net > 0) & ((self.net > 0).sum(1) > 1)[:, None] & self.turned_over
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

    @cached_property
    def turned_over(self) -> np.ndarray:
        """The species that go round, taken and given back each beside another."""
        net = self.net[self.on]
        taken, given = ((net[(net * way > 0).sum(1) > 1] * way > 0).any(0) for way in (-1, 1))
        round_ = self._round(self.on * 1) & taken & given
        return round_ if self.took is None else self._first(
            round_, self.start, self.on, self.took)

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
            (self.takes > 0) & ~(only_lost[:, None] & (self.net < 0)))[
                self.on & (self.row < self.n)].any(0)).any(1)) & ~np.isin(self.row, [*self.steps])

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
        #: What the steps make, and the reaction.
        self.made = (self.net[self.own] > 0).any(0) | np.any(self.goals, 0)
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
        #: The rows' reactions as they run, and these but for the steps' on another form of what the
        #: reaction takes, that are none of it (CREBBP's of CTNNB1{pS33}, beside a scheme taking
        #: CTNNB1{-pS33}), and what nothing is there for then.
        self.flow, its = Flow(self, self.on), self.on & ~self._on_others(composed)
        its &= ~(self.takes[:, ~_grown(self.start | self.flow.made, self.net[its], self.takes[its])
                            ] > 0).any(1)
        self.narrowed = self.flow if (its == self.on).all() else Flow(self, its)
        self._turn_over()
        #: What the reaction takes, as it writes it, that each row beside the steps only turns from,
        #: or into, another state (S{~X}, of `X binds S` beside `S{~X} -> P`).
        self.turning = [[x for x in composed.takes if self.restates(k, x)] for k in range(self.n)]

    def _each(self, xs: Iterable[Agent]) -> list[tuple[np.ndarray, np.ndarray]]:
        """How much of each of ``xs`` each species holds (:meth:`_amount`), and its forms; of
        several that are all there is of one thing going round, each form alone (ERK and ERKP of
        ``ERK -> ERKP``, ``ERKP -> ERK``)."""
        of = [(x, self._amount(x), np.isin(np.arange(len(self.species)), self._forms(x)))
              for x in xs]
        return [(self._amount(x, True) if any((w == v).all() and (forms != its).any()
                                              for _, v, its in of) else w, forms)
                for x, w, forms in of]

    def _amount(self, x: Agent, alone: bool = False) -> np.ndarray:
        """How much of ``x`` each species there holds, as a rate reading it counts: bound to more,
        and in what holds it until the rows give it back (ES of ``E + S -> ES``, ``ES -> E + P``,
        not the KG of ``K + G -> KG``, ``KG -> K``, for G); where they only turn it round, all there
        is of it (:attr:`Flow.rounds`), but another state of it."""
        flow, forms, n = self.flow, self._forms(x), len(self.species)
        its = np.append(w := self._held_as(x), np.zeros(n - len(w))) * np.isin(
            np.arange(n), [*self.there])
        named = [_n(x.name) in {m[0] for m in y} for y in self.species]
        if flow.kept[forms].any() and not alone and len(self.species[forms[0]]) == 1:
            # RAF1{~PEBP1} as RAF1{pY341} and RAF1{-pY341}, which no row turns, each go round.
            some = {i: [w / w[forms].max() for w in flow.rounds if w[i]] for i in forms}
            all_ = np.max([np.all(ws, 0) * sum(ws) for ws in some.values() if ws], 0)
            every, held = self._held_as(Agent(x.name))[:n], flow.held_by(flow.kept)
            other = [not its[y] and (named[y] or y in held
                                     and held[y][:len(every)] @ every > 0 == held[y] @ its)
                     for y in range(n)]
            return np.where(other, 0, np.where(flow.kept, all_, its))
        for some in (w > 0 for w in flow.carried if w[forms].any()):
            leads = _closed((flow.net < 0).T.astype(np.float32) @ ((flow.net > 0) & some) > 0)
            for y, of in flow.held_by(some, forms).items():
                if not (its[y] or named[y]) and leads[y, forms].any():
                    its[y] = of[forms].sum()
        return its

    def given(self, xs: Iterable[Agent], taken: Iterable[Agent] = ()) -> Given:
        """What a rate reading ``xs`` takes as given: each amount it counts, but what the reaction
        takes, unless ``taken`` has it, and all there is of an enzyme the rows only turn round,
        which stays as it is; by what of it comes in, else by what the rows make of it, and that no
        other amount read counts, unless it counts all of this."""
        return self._hold({w.tobytes(): (w, forms) for w, forms in self._each([*(
            x for x in xs if not self._amount(x)[self.took].any()), *taken]) if w.any()})[0]

    def _hold(self, every: dict[bytes, tuple], bound: bool = True) -> tuple[Given, list[bytes]]:
        """``every`` amount, by its key with its forms, as :meth:`given`, and those that are not, as
        no form tells them from the others, but a ``bound`` one."""
        key = (*every, bound)
        if key in self._given:
            return self._given[key]
        flow, eye, tied = self.flow, np.eye(len(self.species)), []
        # All there is of what only goes round stays, unless what is given is a part of it; and a
        # complex of several such, read beside none of them, is as much of each.
        stays = {key for key, (w, forms) in every.items() if flow.kept[w > 0].all() and (
            (abs(flow.net @ w) <= _NONE).all() or ((w > 0) == forms).all()
            and len(self.species[int(forms.argmax())]) == 1
            and sum((r[forms] > 0).all() for r in flow.rounds) > 1
            and not any((v[forms] > 0).any() for other, (v, _) in every.items() if other != key))}
        every = {key: (w, forms) for key, (w, forms) in every.items() if key not in stays or any(
            (w[v > 0] > 0).any() for other, (v, _) in every.items() if other not in stays)}
        amounts, at, also, left = [], [], [], []
        for w, forms in every.values():
            other = np.any([v > 0 for v, _ in every.values() if (v[w > 0] <= 0).any()]
                           + [0 * eye[0]], 0)
            made = (flow.net[flow.net @ w > _NONE] > 0).any(0)
            if (by := next((its for of in (flow.fed, made, forms) if (
                    its := of & forms & ~other).any()), None)) is None or by[at].any():
                left.append((w, forms, made))
            else:
                amounts.append(w)
                first, *more = np.nonzero(by)[0].tolist()
                at.append(first)
                also += [(i, first) for i in more]
        # One with no form of its own stays by those that tell it from the others.
        for w, forms, made in left:
            own = np.all([v <= 0 for v, *_ in left if v is not w] + [eye[0] >= 0], 0)
            able = ([x for x in np.nonzero(of & some & only)[0].tolist()
                     if np.linalg.matrix_rank(np.array([*amounts, w])[:, [*at, x]]) > len(at)]
                    for only in (own, True) for some in (forms, w > 0)[:1 + bound]
                    for of in (flow.fed, made, some))
            if not (its := next(filter(None, able), None)):
                tied.append(w.tobytes())
                continue
            x, *more = its
            amounts.append(w)
            at.append(x)
            also = [of for of in also if of[0] not in its] + [(i, x) for i in more]
            if np.linalg.det(np.array(amounts)[:, at]) < 0:
                at[-2:] = at[:-3:-1]
        given = Given(np.array(amounts).reshape(-1, len(eye)), at, also, np.arange(len(eye)))
        self._given[key] = given, tied
        return given, tied

    def _inputs(self, x: Agent, read: Iterable[Agent]) -> list[tuple[Given, int | None]]:
        """What is :meth:`given`, but the amounts that count only a part of ``x``, free to change
        with it (EGFR{~EGF}, or EGF{!EGFR}, for EGFR), and which of the rest ``x`` is; where the
        rows tie some to each other (EGFR and EGFR{~EGF}, for EGF), each choice of them that can be
        held apart."""
        its, out = self._amount(x), {}

        def apart(every: dict[bytes, tuple]) -> None:
            given, tied = self._hold(every, False)
            if not tied:
                out[given.amounts.tobytes()] = given
            for key in tied[:1]:
                forms = every[key][1]
                for less, (w, _) in every.items():
                    if less != its.tobytes() and (less == key or w[forms].any()):
                        apart({k: of for k, of in every.items() if k != less})

        apart({w.tobytes(): (w, np.isin(np.arange(len(w)), self._forms(y)))
               for w, y in ((self._amount(y), y) for y in read)
               if w.any() and not w[self.took].any() and (
                   (w > its).any() or not (w < its).any())})
        return [(self._shared(given, its), next(
            (i for i, w in enumerate(given.amounts) if (w == its).all()), None))
            for given in out.values()]

    def _shared(self, given: Given, its: np.ndarray) -> Given:
        """What is ``given``, forms that differ only in a state no row changes standing with each
        other: where nothing read, nor ``its`` amount, tells them apart, each row turning them
        treats them alike, and they come in as no more than one form each, their shares never
        change (MAPK1{pT185} and MAPK1{-pT185}, of `DUSP6 dephosphorylates MAPK1 at Y187` beside
        `MAPK1{pT185, pY187} inhibits MAP2K1`)."""
        flow, n, one = self.flow, len(self.species), given.one.copy()
        comes = flow.fed | given.comes
        for name, site in sorted({(m[0], site) for x in self.species for m in x for site in m[2]}):
            classes: dict[frozenset, dict] = {}
            for i, x in enumerate(self.species):
                if states := [m[2][site][0] for m in x if m[0] == name]:
                    rest = frozenset(Counter((m[0], m[1], frozenset(
                        (s, v) for s, v in m[2].items() if (m[0], s) != (name, site)))
                        for m in x).items())
                    classes.setdefault(rest, {})[tuple(states)] = i
            states = sorted({of for its_ in classes.values() for of in its_}, key=str)
            forms = [[of.get(v) for v in states] for of in classes.values()]
            if len(states) < 2 or any(None in of or len(
                    {(*given.amounts[:, i], its[i], comes[i]) for i in of}) > 1
                    for of in forms) or sum(comes[of[0]] for of in forms) > 1:
                continue
            turned = (flow.net[:, [i for of in forms for i in of]] != 0).any(1)

            def swapped(k: int) -> np.ndarray:
                to = np.arange(n)
                for of in forms:
                    to[of[0]], to[of[k]] = of[k], of[0]
                return to

            if all(flow.alike(turned, swapped(k)) for k in range(1, len(states))):
                for of in forms:
                    one[np.isin(one, one[of])] = min(one[i] for i in of)
        also = {(int(one[i]), int(one[z])) for i, z in given.also if one[i] != one[z]}
        return given._replace(at=one[given.at].tolist(), also=sorted(also), one=one)

    def sign(self, x: Agent, rows: set[int] | None = None, read: Iterable[Agent] = ()) -> Effect:
        """What more of ``x``, in each form it stands for, does to the reaction, all else a rate
        reads (``read``) as it is (:meth:`given`), or, of amounts the rows tie to each other, any
        that can be (:meth:`_inputs`): the change of its flux at steady state, whatever the rates.
        What the rows start from flows in and everything flows out at one rate, but the forms of a
        molecule going round (:attr:`Flow.rounds`): more of one is more of them all. The flux is
        the least any product flows out with, for each time the reaction makes it. Of what the
        reaction takes or makes, ``rows`` alone see more of it, and of a complex only those
        naming its molecule (more CSK{!SRC} is no more SRC for a row naming SRC alone)."""
        told = Effect.EITHER if self.large else Effect.NONE
        for given, more in [] if self.large else self._inputs(x, read):
            told |= self._sign(x, rows, given, more)
        return told

    def _sign(self, x: Agent, rows: set[int] | None, given: Given, more: int | None) -> Effect:
        """As :meth:`sign`, with these amounts ``given``, ``x`` the one at ``more``."""
        forms, name = self._forms(x), _n(x.name)
        limiting = self.flow.limiting(given)
        spent = np.ones(len(self.flow.net), bool)
        if beside := {m[0] for i in forms for m in self.species[i]} - {name}:
            named = {j for j, names in enumerate(self.rows) if name in names}
            used = (self.flow.takes[~np.isin(self.flow.row % self.n, [*named])] > 0).any(0)
            if any(m[0] in beside for i in np.nonzero(used)[0] for m in self.species[i]):
                if rows is None:  # used up, it is not lost; turned from form to form, it is
                    spent = self.flow.net[:, forms].sum(1) >= 0
                rows = named if rows is None else rows & named
        # Each form of it, or, where what it counts is given, that.
        each = [[i] for i in forms] if rows is not None or more is None else [None]

        def of_all(ways: Iterable[Effect]) -> Effect:
            on = Effect.NONE
            for way in ways:
                if (on := on | way) and on.sign is None:
                    break
            return on

        given = {"given": given, "more": None if each[0] else more}
        told = of_all(self.flow.flux(each[0] and forms, rows, w, spent=spent, **given)
                      for w in limiting)
        if told and told.sign is None and spent.all():
            its = of_all(self.flow.settled(x, rows, w, **given) for x in each for w in limiting)
            told = its if not its or its.sign else told | its
        return told

    def restates(self, k: int, x: Agent) -> bool:
        """Whether row ``k``, beside the steps, only turns ``x`` from, or into, another state."""
        its, every = (self.net[:, :len(w)] @ w for w in map(self._held_as, (x, Agent(x.name))))
        on = (self.row % self.n == k) & self.on & ~self.own
        return bool((on & (its != 0) & (every == 0)).any())

    def drives(self, k: int, xs: Iterable[Agent]) -> bool:
        """Whether row ``k``, alone and with those it turns an enzyme with, turning faster changes
        at steady state the flux of the reaction (:meth:`sign`), or, another row undoing all it does
        (``CRE + ATP -> PCR + ADP`` beside ``PCR + ADP -> CRE + ATP``), how much there is of one of
        ``xs`` that is no enzyme going round."""
        if self.large:
            return True
        rows, its = self.round[k], self.narrowed
        return all(on.turned_by({k}) for on in (self.flow, its)) or any(
            its.moves(None, rows, 0 * self.products[0], self.counted(x))
            for x in xs if not self.turned[self._forms(x)].any()) and its.turned_by(rows, True)

    def leads_on(self, k: int, xs: Iterable[Agent]) -> bool:
        """Whether what row ``k`` changes leads to how much the reaction makes, given ``xs``
        (:meth:`given`). One beside the steps, with those it turns an enzyme with, changes more
        than forms these name one of each and what the reaction takes, or this alone, and is given
        what it only turns of this (:attr:`turning`) too: the reaction goes by how much of it there
        is as its scheme writes it. What a step makes is passed on by the steps to each product it
        would be."""
        if self.large:
            return True
        flow, given = self.flow, self.given(xs, [] if k in self.steps else self.turning[k])
        row, at = flow.row % self.n, given.comes
        if k in self.steps:
            net, takes = (of[np.isin(row, [*self.steps])] for of in (flow.net, flow.takes))
            makes = (flow.net[row == k] > 0).any(0)
            return all((self._to_these(w > 0, net * ~cut, takes) & makes & ~cut).any() == (
                self._to_these(w > 0, net, takes) & makes).any()
                for w in flow.products for cut in [at & ~(w > 0)])
        on = (flow.net[np.isin(row, [*self.round[k]])] != 0).any(0)
        its = np.isin(np.arange(len(on)), [i for of in map(self._forms, xs) if len(of) == 1
                                           for i in of]) & ~flow.made & ~self.took
        only = (on & its).any() and not on[~(its | self.took)].any()
        its = self.narrowed if self.turning[k] else flow
        even = np.nonzero(self._even(k, given))[0].tolist()
        return not only and its.leads(k, given._replace(at=[*given.at, *even])) and any(
            its.moves(None, {k}, w, given=given, held=its.kept & held)
            for w in its.limiting(given) for held in (False, True))

    def _even(self, k: int, given: Given) -> np.ndarray:
        """The forms of each amount ``given`` whose shares of it stay as they are however fast row
        ``k`` turns, so given too: the molecule one no row makes or removes, and the rows turning
        these forms into each other, with each that does not commute with one of them on it, all but
        ``k`` and by nothing that leads to (RAF1{~PEBP1}, which AKT1 inhibits as it does the RAF1
        bound to PEBP1, given `PEBP1 binds RAF1`)."""
        flow, holds, n, rows = self.flow, self._parts(), len(self.species), range(self.n)
        net, row, out = flow.net + 0., flow.row % self.n, np.zeros(n, bool)
        some = np.random.default_rng(0).random(n + int(flow.way.max()) + 1)
        ends = self.took | np.any([w > 0 for w in self.products], 0)
        whole = ~(net @ holds).any(0) & ~holds[ends].any(0) & (holds.max(0) == 1)
        whole &= np.sum([(holds[w > 0] > 0).all(0) for w in given.amounts], 0) == 1
        for w, m in product(given.amounts > 0, np.nonzero(whole)[0]):
            turn = net * (holds[:, m] > 0)
            if not w.any() or (holds[w, m] == 0).any() or (turn.clip(None, 0).sum(1) < -1).any():
                continue
            by = flow.takes + turn.clip(None, 0)  # how often each turns a form of it into another
            fast = flow.scale * some[n + flow.way] * np.prod(some[:n] ** by, 1)
            does = [turn[row == j].T @ (fast[:, None] * (turn < 0))[row == j] for j in rows]
            apart = [[np.allclose(x @ y, y @ x, 0, _NONE) for y in does] for x in does]
            among = {*row[((turn != 0) & w).sum(1) > 1].tolist()}
            among = _closed(~np.array(apart) | (np.eye(self.n) > 0))[[*among]].any(0)
            turn = (turn != 0)[on := among[row] & turn.any(1)]
            forms = _closed(turn.T @ (turn * 1.) + np.eye(n) > 0)[w.argmax()]
            moved = (net != 0) & ~w
            led = _closed(((flow.takes > 0) & ~w).T @ (moved * 1.) + np.eye(n) > 0)[
                moved[row == k].any(0)].any(0)
            if not (among[k] or (w & ~forms).any() or by[on][:, led].any()):
                out |= w
        return out

    def flows_in(self, x: Agent) -> bool:
        """Whether any form of ``x`` is there but by these rows."""
        return bool(self.flow.fed[[*self.forms(x)]].any())

    def _between(self, net: np.ndarray) -> np.ndarray:
        """What only the reactions ``net`` beside the steps make, using it up, and take."""
        return self._led_on(net) & ~self.made & ~(self.net[self.own] < 0).any(0)

    def _supplied(self, ends: np.ndarray) -> np.ndarray:
        """The species holding a molecule, none of the ``ends``, that a row makes of nothing, or,
        another removing it, of what it is never turned back into: it comes in as that makes it
        alone."""
        holds = self._parts() > 0
        net, takes = self.net[self.on], self.takes[self.on] > 0
        new = (net @ holds > 0) & ~(takes @ holds)
        for i in np.nonzero(new.any(0))[0]:
            its = holds[:, i]
            to, on = self._to_these(its, net, 0 * net), self._from_these(its, net)
            lost = ((net[:, its] < 0).any(1) & ~(net[:, to] > 0).any(1)).any() and its.sum() > 1
            new[:, i] &= (net >= 0).all(1) | (lost & ~(net[:, on] < 0).any(1))
        return (holds & new.any(0) & ~holds[ends].any(0)).any(1)

    @cached_property
    def sources(self) -> set[int]:
        """The rows making something of nothing, by nothing: the constant's."""
        row, takes = (self.row % self.n)[self.on], self.takes[self.on]
        return {*row.tolist()} - {*row[takes.any(1)].tolist()}

    def supply(self, ends: set[str]) -> Iterator[tuple[str, set[int], list[int], list[int]]]:
        """Each molecule, none of the ``ends`` the reaction takes or makes, that a row makes, or
        removes, nothing turning into it or it into anything, or that is used up in one of several
        forms: the species holding it, and the rows that make, and that remove, some of it, counting
        with it what gives it back (ES of ``E + S -> ES``, ``ES -> E + P``)."""
        net, holds = self.flow.net, self._parts()
        change = net @ holds
        for i, name in enumerate(self._names()):
            if name in ends or not (its := change[change[:, i] != 0]).any():
                continue
            more = net[change[:, i] != 0][:, holds[:, i] == 0]  # O2 turns HIF1A in
            alone = ((its * np.sign(its[:, [i]]) >= 0).all(1) & ~(  # HIF1A + O2 -> HIF1A{pP564}
                (more > 0).any(1) & (more < 0).any(1))).any()
            its, of, all_ = holds[:, i] > 0, holds[:, i], self.flow.carried
            if len(all_) and (by := _solved(
                    np.ones(len(all_)), A_eq=all_[:, its].T, b_eq=of[its])) is not None:
                of = by @ all_ * (its | self._from_these(its, net) & self._to_these(
                    its, net, 0 * net))
            up, down = (sorted({*(self.flow.row[net @ of * way > _NONE] % self.n).tolist()})
                        for way in (1, -1))
            if alone or down and its.sum() > 1:
                more = self.flow.held_by(read := of > _NONE)  # FS, lost, is F lost
                of = next((self.species[j][0][0] for j in np.nonzero(of > _NONE)[0]
                           if j not in more), name)
                yield of, {*np.nonzero(its | read)[0].tolist()}, up, down

    def takes_part(self, x: Agent) -> set[int]:
        """The steps taking ``x``, or turned by it, and the rows beside them that :meth:`pass_on`
        it, or would but for another undoing them."""
        if self.large:
            return {j for j, names in enumerate(self.rows) if _n(x.name) in names}
        its = {*(self.row % self.n)[self.on & (
            self.takes[:, self._forms(x)] > 0).any(1)].tolist()}
        return {k for k in its & self.leads if k in self.steps or self.pass_on(k, x) or (
            not self.flow.turned_by(self.round[k]) and self.flow.turned_by(self.round[k], True))}

    def pass_on(self, k: int, x: Agent) -> bool:
        """Whether row ``k`` changes the flux of the reaction given back what it uses up of
        ``x``."""
        of = np.isin(np.arange(len(self.species)), self._forms(x))
        held = [None, *([of & self.took] if (of & self.took).any() else [])]
        return self.large or all(any(self.flow.moves(None, self.round[k], w, back=of, held=on)
                                     for w in self.flow.limiting()) for on in held)

    def counts(self, x: Agent, read: Iterable[Agent]) -> bool:
        """Whether more of ``x`` changes the flux of the reaction, all else ``read`` as it is, or
        with how much there is of each form of what the rows only turn round held."""
        if self.large:
            return True
        return any(self.flow.moves(
            self._forms(x) if its is None else None, None, w, held=held, given=given, more=its)
            for given, more in self._inputs(x, read) for held in (None, self.flow.kept)
            for its in [None if more is None or held is not None and held[given.at[more]] else more]
            for w in self.flow.limiting(given))

    def standing(self, acts: list[list[Agent]], takes: list[list[Agent]]
                 ) -> Callable[[Iterable[Agent]], set[int]]:
        """What says which rows some amounts stand for: each that one of them acts in (``acts``, by
        role), a complex for what it holds too, but one using it up beside something else it acts
        by; each on a way from there to a row changing what the reaction makes, every row on it
        turned, form by form, by the change of the one before it in what it goes by, which no other
        on it or that the amount itself acts in changes; and each all of what it acts by, or, acting
        by nothing, ``takes``, is read or such rows change."""
        if self.large:
            return lambda xs: {*range(self.n)}
        net, used, n = self.flow.net, self.flow.takes > 0, range(self.n)
        its = [self.flow.row % self.n == k for k in n]
        made, fed = self.flow.made, self.flow.fed

        def seen(x: Agent, k: int) -> np.ndarray:
            """Which species of ``x``, whatever it is bound to, row ``k`` takes."""
            return used[its[k]].any(0) & (self._held_as(x) > 0)

        goes = [(k, of, by) for k in n for by, some in (
            (True, acts[k]), (not acts[k], takes[k])) for x in some if (of := seen(x, k)).any()]

        def changes(k: int, of: np.ndarray, on: np.ndarray | bool = True) -> bool:
            return bool((abs(net[its[k] & on][:, of].sum(1)) > _NONE).any())

        def uses(k: int, of: np.ndarray | list[int]) -> bool:
            return bool((net[its[k]][:, of] < 0).any())

        # What each row goes by: of one acting by nothing, what others make, where they make any,
        # as the rest is there for the reaction or another row.
        every = [[of for x in acts[k] or [x for x in takes[k] if self.fed(x, k)] or takes[k]
                  if (of := seen(x, k)).any()] for k in n]

        #: What flows in, but for what holds something else.
        free = fed & ~np.isin(np.arange(len(made)), [
            x for w in self.flow.rounds for x in self.flow.held_by(w > 0)])

        def returns(j: int, k: int, of: np.ndarray) -> bool:
            """Whether row ``j`` gives back what flows in ``of`` that row ``k`` uses up, out of what
            that makes of it, acting by something else."""
            out = (net[its[k]] > 0).any(0) & ~np.any([of, *every[j]], 0)
            return uses(k, of) and (of & free).any() and uses(j, out) and bool(
                (net[its[j]][:, of] > 0).any())

        def hands(j: int, k: int, of: np.ndarray, by: bool = True) -> bool:
            """Whether row ``j`` may hand on ``of``, which it changes, to row ``k``, going by it:
            not by giving it back, nor a step what the reaction makes, or, to one acting, what flows
            in, or, to one beside acting ``by`` something else, what that keeps from a step."""
            return not returns(j, k, of) and not (j in self.steps and (
                (of & (made | fed if acts[k] else made)).any() or not by and k not in self.steps
                and any(i in self.steps and (x & of).any() and changes(k, x) for i, x, _ in goes)))

        def turned(k: int, by: np.ndarray) -> np.ndarray:
            """What row ``k`` changes with the change ``by`` of what it takes, no two amounts
            alike."""
            takes, x = self.flow.takes[its[k]], 1 + np.sqrt(np.arange(len(by)) + 2)
            return net[its[k]].T @ (np.prod(x ** takes, 1) * (takes @ (by / x)))

        def ways(way: list[int], does: np.ndarray, of: np.ndarray, own: set[int]) -> set[int]:
            """The rows on each way on from ``way``, whose last changes what it ``does`` by those
            before, to what the reaction makes: each by none of the species ``of`` alone, nor of
            what the rows before the last, or the rows ``own``, change; one may go by what it
            changes itself, once."""
            return ({*way} if (abs(does[made]) > _NONE).any() else set()).union(*(
                ways([*way, k], turned(k, does), of, own) for k, x, by in goes
                if does[x].any() and (x & ~of).any() and (
                    way[-2:] != [k, k] if k == way[-1] else
                    k not in way and not (x & made).any() and hands(way[-1], k, x, by)
                    and not any(changes(j, x) for j in {*way, *own} - {way[-1], k}))))

        def led(rows: set[int], read: np.ndarray) -> set[int]:
            """The ``rows`` and those they lead on to, each going by nothing but what is ``read`` or
            they change, and changing but what it does of that; one changing what is read, and not
            using up what it goes by, only where all this is made of is read."""
            first = on = np.isin(self.flow.row % self.n, [*rows])

            def follows(k: int, of: np.ndarray) -> bool:
                if (of & read).any():
                    return True
                handed = any(changes(j, of, on) and hands(j, k, of) for j in rows)
                return handed and (uses(k, of) or not (
                    fed & ~read & self._to_these(of, net, 0 * net)).any() or not any(
                        (y & read & self._to_these(of, abs(net), used)).any() and changes(k, y)
                        for _, y, _ in goes))

            while more := {k for k in {*n} - rows if every[k] and all(
                    follows(k, of) for of in every[k])}:
                rows = rows | more
                its_ = np.isin(self.flow.row % self.n, [*rows])
                while (now := first | its_ & used[:, read | (abs(net[on]) > _NONE).any(0)].any(1)
                       ).sum() > on.sum():
                    on = now
            return rows

        @cache
        def alone(forms: frozenset[int]) -> set[int]:
            """The rows one amount, of these ``forms``, stands for."""
            read = np.isin(np.arange(len(made)), [*forms])
            of, rows = read, set()
            for w in self.flow.rounds:
                for y, held in self.flow.held_by(w > 0).items():
                    of = of | of[y] & (held * w != 0)
            for k in n:
                by = [y for y in ([*self.forms(y, k)] for y in acts[k]) if of[y].any()]
                if by and (len(by) == len(acts[k]) or not all(uses(k, y) for y in by)):
                    rows.add(k)
            own = {k for k in rows if used[its[k]][:, [*forms]].any()}
            of = of & fed if (of & fed).any() else of
            return led(rows.union(*(ways([k], net[its[k]].sum(0), of, own) for k, y, by in goes if (
                by or k in self.steps) and (y & of).any())), read)

        def stand(xs: Iterable[Agent]) -> set[int]:
            some = {frozenset(self.forms(x)) for x in xs}
            return led(self.sources.union(*map(alone, some)), np.isin(
                np.arange(len(made)), [*frozenset().union(*some)]))

        return stand

    def _turn_over(self) -> None:
        """Reads each reaction beside the steps' that turns an enzyme between its forms
        (:meth:`_enzymes`) as all of each turnover it is of, as one row catalysed by it would be
        (`CKM + PCR + ADP -> CX`, `CX -> CKM + CRE + ATP` as `PCR + ADP -> CRE + ATP by CKM`), and
        one of none (`CX -> CKM + PCR + ADP`) as changing nothing; one only losing a form is of
        its rows."""
        at: dict[int, list] = {r: [] for r in range(len(self.net))}
        for weighs in self._enzymes():
            held = weighs > 0
            kept = abs(self.net @ weighs) <= _NONE
            its = self.on & kept & (self.net[:, held] != 0).any(1)
            if some := self._turns(its, held):
                lost = self.on & (self.net[:, held] <= 0).all(1) & (self.net[:, held] < 0).any(
                    1) & (self.takes[:, ~held] == 0).all(1)
                rows = frozenset((self.row[its | lost] % self.n).tolist())
                for j in rows:
                    self.round[j] |= rows
                    self.enzyme[j] |= {*np.nonzero(held)[0].tolist()}
                for r in np.nonzero(its)[0]:
                    at[r] += [(on / on[r] @ self.net, rows) for on in some if on[r]] or [
                        (0 * self.net[r], rows)]
        its = [(r, *of) for r, ways in at.items() for of in ways or [(self.net[r], frozenset())]]
        #: Whether each reaction is catalysed, by what it leaves as it was or an enzyme it turns.
        self.catalysed = np.array([bool(rows or self.kept[self.way[r]]) for r, _, rows in its])
        #: The forms of any enzyme that a row with none of its own turns (not COA's, of ACSL1's and
        #: ACOT7's), and what each changes for others to take, those too.
        self.turned = np.isin(np.arange(len(self.species)), [*set().union(*(
            self.enzyme[k % self.n] for k, w in zip(self.row, self.way) if not self.kept[w]))])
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
        for mode in self._balance(self.net[its][:, held].T):
            on = np.zeros(len(self.net))
            on[its] = mode
            rows, change = {*self.row[on > 0].tolist()}, on @ self.net
            if change.any() and not any(self._doing(rows - {j}, change) for j in rows):
                out.append(on)
        return out

    def _enzymes(self) -> list[np.ndarray]:
        """How much of each enzyme that rows beside the steps bring back as it was is in each of
        the forms they turn it through, all of it from one into the next: none that anything else
        acts by or turns two of, nor one the reaction holds."""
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
                kept = self._balance(net[:, forms]) @ np.eye(len(held))[forms]
                if not (kept := kept[kept[:, x] > 0]).any():
                    continue
                weighs = min(kept, key=lambda of: of.sum() / of[x])
                other = self.on & ((abs(self.net @ weighs) > _NONE) | (
                    self.net[:, weighs > 0] == 0).all(1))
                if ((weighs > 0) & (self.takes[other] > 0).any(0)).sum() < 2:
                    out[weighs.tobytes()] = weighs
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
            if back is not None and any(name_key(x) == name_key(t) for x in subjects):
                subjects.append(back)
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
