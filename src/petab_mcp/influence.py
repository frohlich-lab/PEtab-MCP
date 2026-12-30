"""What drives the reaction of a joint binding's rows (:data:`statements.JOIN`), read off the
reaction network of them all, in whatever order they are joined.

Each row is built by mass action (the library's own entry where it has one, else INDRA's default,
else a basal step), and BioNetGen expands them into one network: how much of each form each
reaction takes, and what it changes of each (its column of the stoichiometric matrix). An input is
signed by the way more of it changes the flux of the reaction at steady state, whatever the rates;
one that may change it either way is unsigned (:meth:`Network.sign`).

More or less of a form turns the reactions taking it faster or slower, by how many of it they take,
and that changes what they change; so a change goes from row to row, each once, to what the
reaction makes (:meth:`Network._trails`). The rows it passes are those an input stands for
(:meth:`Network.stands_for`), and a row none of whose changes gets there leads nowhere
(``leads``)."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from itertools import combinations, count, product
from math import prod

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


def _det_signs(mats: np.ndarray) -> set[int] | None:
    """The signs of the coefficients of the determinant of a sum of ``mats``, each some positive
    amount; ``None`` where there are too many."""
    mats = mats[(mats != 0).any((1, 2))]
    if not len(mats):
        return set()
    mats = np.unique(np.round(mats / abs(mats).max((1, 2), keepdims=True), 12), axis=0)
    size, order = mats.shape[1], np.argsort((mats != 0).sum((0, 1)))
    # Column by column, over the rows taken: how often each of the ``mats`` is in a term, its size.
    terms = {0: (np.zeros((1, len(mats)), np.int8), np.ones(1))}
    for col in order:
        new: dict[int, list] = {}
        if sum(of.size for of, _ in terms.values()) > _MOST_TERMS:
            return None
        for used, (of, sizes) in terms.items():
            for i in range(size):
                if used >> i & 1 or not len(on := np.nonzero(mats[:, i, col])[0]):
                    continue
                more = np.repeat(of[None], len(on), 0)
                more[np.arange(len(on)), :, on] += 1
                by = (-1) ** (used >> i + 1).bit_count() * mats[on, i, col]
                new.setdefault(used | 1 << i, []).append(
                    (more.reshape(-1, len(mats)), np.outer(by, sizes).ravel()))
        terms = {}
        for used, parts in new.items():
            of, at = np.unique(np.vstack([p[0] for p in parts]), axis=0, return_inverse=True)
            sizes = np.concatenate([p[1] for p in parts])
            total = np.bincount(at.ravel(), sizes)
            some = abs(total) > _NONE * np.bincount(at.ravel(), abs(sizes))
            terms[used] = of[some], total[some]
    turned = round(np.linalg.det(np.eye(size)[order]))
    return {int(np.sign(v)) * turned for _, sizes in terms.values() for v in sizes}


def _over(change: dict[tuple, float], whole: dict[tuple, float]) -> set[int] | None:
    """The signs of the terms of ``change`` over ``whole``, positive at any steady state that
    lasts, without what both are a multiple of (A growing by itself less what is lost of it, for
    what only turns it from state to state); ``None`` where that shows nothing."""
    if not whole or len(change) + len(whole) > _MOST_SHARED:
        return None
    some = np.nonzero(np.any([*change, *whole], 0))[0]
    over = sympy.ring([f"x{i}" for i in some], sympy.QQ)[0]
    top, low = (over.from_dict({tuple(of[i] for i in some): sympy.QQ(round(v * 5040), 5040)
                                for of, v in its.items()}) for its in (change, whole))
    both = top.gcd(low)
    top, low = ({1 if v > 0 else -1 for v in x.quo(both).values()} for x in (top, low))
    return {v * w for v in top for w in low} if len(low) == 1 else None


#: The most terms the change of a flux is summed over: past it an input is unsigned.
_MOST_TERMS = 400_000
#: The most terms looked through for what a change shares with what it is divided by.
_MOST_SHARED = 400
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

    def _asked(self, goals: list[np.ndarray]) -> list[np.ndarray]:
        """Of ``goals``, how much each species holds of each, those that are no by-product of
        another: one the rows make without that, all they hand each other balanced, but not that
        without it (ADP, of a step and its way back too), of what the reaction takes, by no source
        of it (IL6, making IP1) nor drain of that (GAPDH, of the G3P that `FBP -> DHAP + G3P` makes
        with DHAP), each row beside told by its whole round, whatever takes a complex of it apart
        again."""
        if len(goals) < 2:
            return goals
        does, net = self.net[self.own], self.net[self.on & ~self.own]
        its = self._from_these(self.took, does)
        net = self._modes(net, self._led_on(net) & ~does.any(0)) @ net
        net = net[(net[:, does.any(0)] > _NONE).any(1)]
        handed = self._handed(np.vstack([does, net])) & ~self.took & ~np.any(goals, 0)

        def alone(w: np.ndarray, of: np.ndarray) -> bool:
            led = self._from_these(self.took, np.where(w > 0, 0, self.net[self.on]))
            some = np.vstack([does, net[(net[:, led] < -_NONE).any(1) & ((net @ of > -_NONE) | (
                net[:, its & ~(of > 0)] > _NONE).any(1))]])
            return _solved(np.ones(len(some)), A_ub=-(some @ w)[None], b_ub=[-1],
                           A_eq=np.column_stack([some[:, handed], some @ of]).T,
                           b_eq=np.zeros(handed.sum() + 1)) is not None

        return [w for w in goals if not any(
            alone(w, of) and not alone(of, w) for of in goals if of is not w)]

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


class Network(Reactions):
    """The reactions of a chain's rows, asked what drives the reaction they are (see the module
    docstring)."""

    def __init__(self, over: tuple[Statement, ...], rows: list[str], composed: Composed,
                 steps: frozenset[int], every: bool = False):
        from .constraints import _subjects

        vars(self).update(vars(reactions(over, rows)))
        self._known: dict[int, dict[int, set[int]]] = {}
        #: The rows by which, with each row, an enzyme comes back as it was, and it with what
        #: carries it on the way (:meth:`_turn_over`).
        self.round, self.enzyme = [{j} for j in range(len(over))], [set() for _ in over]
        self.taking: dict[tuple[bytes, int | None], list[np.ndarray]] = {}
        self.routes: list[frozenset[int]] | None = None
        self.limits: list[np.ndarray] | None = None
        self.rounds: list[np.ndarray] | None = None
        self.shed: np.ndarray | None = None
        self.stay: np.ndarray | None = None
        #: The agents whose sign took too many terms (:data:`_MOST_TERMS`).
        self.unsolved: list[Agent] = []
        self.lost = False
        #: Whether its rows make too many forms to follow (:data:`_MOST_SPECIES`).
        self.large = self.large or len(self.species) > _MOST_SPECIES
        #: The network asked after ``every`` product, for the rows that lead to none this one is.
        self.rest: Network | None = None
        #: The rows that lead to a by-product alone.
        self.apart: set[int] = set()
        #: The rows that drive the reaction, or make it.
        self.leads = set(range(len(over)))
        #: What is ever there: what the reaction takes and makes, what else the rows start from
        #: (:meth:`present`), and all they make of these.
        self.there: set = {*range(len(self.species))}
        if self.large:
            return
        self.species = [*self.species]
        #: What each row's subjects may be.
        self.acting = [{i for a in _subjects(s) for i in self.forms(a)} for s in over]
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
        #: Which reactions turn: the steps' only of what comes of what it takes, is new or, by
        #: another row, becomes some of that.
        new = self._anew(steps)
        its = self._from_these(took | (self.net[new] > 0).any(0) | (not took.any()),
                               self.net[self.on])
        # A step none of whose reactions these turn, on what it starts from (PTSI's `PEP -> HPRP`).
        cold = [k for k in steps if not (self.net[(self.row == k) & self.on][:, its] < 0).any()]
        its |= self._from_these(self.start & (self.net[self.on & np.isin(
            self.row, cold)] < 0).any(0), self.net[self.on])
        its |= (self.net[self.on & ~self.own & (self.net[:, its] > 0).any(1)] < 0).any(0)
        self.live = self.on & (~self.own | new | (self.net[:, its] < 0).any(1))
        self._aim(composed, every)
        lost = self._vacuous(over)
        #: The steps' reactions that are none of it, on a form of what it takes that it does not
        #: take (CREBBP's of CTNNB1{pS33}, beside a scheme taking CTNNB1{-pS33}).
        self.other = self._on_others(composed)
        #: The reactions a path ends at: the steps', and those of what these make changing how much
        #: of it there is.
        its = np.transpose(self.goals)
        turning = np.array([[len(rows) > 0] for rows in self.turnover])
        self.ends = (self.own | self.on & (((self.takes @ its > 0) | turning) & (
            abs(self.net @ its) > _NONE)).any(1)) & ~lost & ~self.partly
        self.ends &= (~self.idle | (not self.spare)) & ~self.other
        self.leads = {*self.steps, *(j for j in {*range(self.n)} - self.steps if any(
            self._trails(j, turns) for turns in np.eye(len(self.net))[
                (self.row == j) & self.live & ~lost]))}
        self.leads = set().union(*(self.round[j] for j in self.leads))
        if self.spare and (left := {*range(self.n)} - self.leads):
            self.rest = Network(over, rows, composed, steps, every=True)
            self.apart = left & self.rest.leads
            self.leads |= self.apart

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
            False] * self.n)[self.row % self.n] | np.array([bool(self.kept[w]) for w in self.way])
        fed = (self.net < 0) & ~np.any(self.goals, 0) & (self.turned | np.array([
            (self.net[self.on & (self.row != j)] > 0).any(0) for j in self.row]))
        only_lost = ((self.net < 0).sum(1) == 1) & (self.net <= 0).all(1)
        return ((self.net < 0).sum(1) == 1) & ~(acts | fed.any(1) | ((self.net > 0) & (
            ((self.takes > 0) & ~(only_lost[:, None] & (self.net < 0)))[
                self.on & (self.row < self.n)].any(0) | (
                self.net[self.own] > 0).any(0))).any(1)
            ) & ~np.isin(self.row, [*self.steps])

    def _aim(self, composed: Composed, asked: bool) -> None:
        """What is asked after (``goals``, how much each species holds of it): what the reaction
        makes, but, beside something else, what some of the rows make between them without another
        of these, and not that without it (ADP, of a step and its way back too). Making nothing,
        how often its steps turn, counted as one more species.
        ``makers``, of each, the steps making it."""
        goals = [x for x, e in composed.makes if e > 0]
        self.goals = [w / w[w > 0].min() for x in goals if (w := self._held_as(x)).any()]
        every = self.goals
        self.goals = self._asked(self.goals)
        spare = [w for w in every if not any(w is of for of in self.goals)]
        if asked:
            self.goals, spare = every, []
        if not self.goals:
            last = np.isin(self.row, [*self.ending(
                {*self.steps}, -1 * self.took, self.net)]) & self.own
            self.species.append([])
            self.net = np.column_stack([self.net, last])
            self.takes = np.column_stack([self.takes, 0 * self.own])
            self.start, self.took = (np.append(x, False) for x in (self.start, self.took))
            self.slots = np.concatenate([self.slots, 0 * self.slots[:, :, :1]], 2)
            self.held = [[np.append(held, 0) for held in taken] for taken in self.held]
            self.goals = [np.eye(len(self.species))[-1]]
        self.makers = [of for w in self.goals
                       if (of := {*self.row[self.own & (self.net @ w > 0)].tolist()})]
        own = self.net[self.own]
        #: What each thing asked after, a by-product too, is made of on the way there.
        self.ways = [self._from_these(w > 0, -own) for w in [*self.goals, *spare]]
        self.spare = spare  # its by-products
        #: What the steps make, and all that is asked after.
        self.made = (own > 0).any(0) | np.any([*self.goals, *spare], 0)
        self.told: dict[tuple, int] = {}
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
        self.plain = self.net[self.on], self.takes[self.on], self.way[self.on], self.scale[
            self.on], self.row[self.on], self.own[self.on]
        self._turn_over()
        self.partly = self._makes_part()
        #: The steps on the way to none of the goals.
        self.idle = self.own & ~(self.net[:, np.any(self.ways[:len(self.goals)], 0)] > 0).any(1)

    def _makes_part(self) -> np.ndarray:
        """The reactions beside the steps by which some of what is asked after is made, by these
        run on, and not the rest, nor all that one step makes of it, whatever more of it they need
        given back (J of `J increases P` beside `S -> P + Q`, not `S -> P + X`, `X -> Q`, `J
        increases X`; NS5B of `NS5B + P -> C`, `C -> NS5B + P + P`; CKB's `CRE + ATP -> PCR + ADP`
        beside `F6P + ATP -> FBP + ADP`, whatever its way back, by CKM in one row or in as many as
        it takes; not `W -> P`, giving back what `P -> W` takes; nor of what goes round in the
        steps, ATP of `B + ATP -> A + ADP`, `D + ADP -> B + ATP`): more of one alone is no more of
        what makes both, as less of one is less."""
        out, use = np.zeros(len(self.net), bool), np.nonzero(self.on & ~self.own)[0]
        if (n := len(self.goals)) > 1 and len(use):
            net, of = self.net[use], np.any(self.ways[:n], 0)
            modes = self._modes(net, self._from_these(of, net) & ~of & (self._led_on(
                net) | self._handed(net) & ~self._from_these(self.took, net)))
            net = net * ~(self._round(self.own) & ~np.any(self.goals, 0))
            steps = {tuple(self._helps(g, of) == 1 for g in range(n)) for of in self.net[self.own]}
            for mode in modes:
                gain = [self._helps(g, mode @ net) for g in range(n)]
                out[use] |= (mode > _NONE) & ({*gain} == {0, 1} and not any(
                    any(of) and all(x or not y for x, y in zip(gain, of)) for of in steps))
        return out

    def _makes(self, turns: np.ndarray, change: np.ndarray, *others: np.ndarray) -> bool:
        """Whether the ``change`` of the reactions that turn may be more of the reaction: of all it
        makes, where one of them makes some of that alone, or, however often each of the
        ``others`` before it goes with it, do so together."""
        if not (self.partly & (turns > 0)).any():
            return True
        of = np.array([[self._helps(g, c) for g in range(len(self.goals))]
                       for c in (change, *others)])
        return (of > 0).any(0).all() and (of >= 0).all()

    def _helps(self, g: int, change: np.ndarray) -> int:
        """Whether a reaction's ``change`` is, of what goal ``g`` is made of (``ways``), that of
        steps run on and of things made (1), or of steps run back and of things used up (-1): but
        for what the reaction takes, which only tells where it is both (CD39's `ADP -> AMP`, beside
        AK1's `ADP + ADP -> ATP + AMP` and `AMP -> ADP`) or makes nothing a step does (GSK3B's
        CTNNB1{pS33} of the CTNNB1{-pS33} `CTNNB1 -> CTNX` takes alike)."""
        if g < len(self.goals) and abs(of := change @ self.goals[g]) > _NONE:
            return int(np.sign(of))
        if (key := (g, change.tobytes())) not in self.told:
            for way in (self.ways[g] & ~self.took, self.ways[g]):
                steps = self.net[self.own][:, way].T
                on, back = (int(change[way].any() and _solved(
                    np.zeros(steps.shape[1]), A_ub=steps, b_ub=change[way] * by) is not None)
                    for by in (1, -1))
                if on == back == 0 or on != back and (
                        change[way & self.made] * (on - back) > 0).any():
                    break
            self.told[key] = int(on) - int(back)
        return self.told[key]

    def _told(self, turns: np.ndarray, x: int | None = None, spare: bool = True) -> set[int]:
        """The signs the reactions that turn, by how much, drive the reaction with themselves, by a
        by-product too if ``spare``, or if used up. What they use up of the species ``x`` that
        turns them tells nothing against it."""
        change = turns @ self.net
        if self._loses(given := self._given(change, x)):
            return {-1}
        return ({1} & self._does(change, spare) if self._makes(turns, change) else set()) | (
            {-1} & self._does(given, spare))

    def _loses(self, change: np.ndarray) -> bool:
        """Whether a ``change`` uses up some of what the reaction makes, a by-product too (BTRC's
        `IKBAP -> IKBUB` beside `NI -> NFKB + IKBAP`)."""
        return any(change @ w < -_NONE for w in [*self.goals, *self.spare])

    def _does(self, change: np.ndarray, spare: bool = True) -> set[int]:
        """The signs a ``change`` drives the reaction with: by a goal, else, if ``spare``, by the
        by-products, but for what makes one, which tells nothing (ADP, of any kinase)."""
        n = len(self.goals)
        return {self._helps(g, change) for g in range(n)} - {0} or {
            self._helps(n + g, np.where((w > 0) & (change > 0), 0, change))
            for g, w in enumerate(self.spare if spare else [])} - {0} or {0}

    @staticmethod
    def _given(change: np.ndarray, x: int | None, of: np.ndarray | None = None) -> np.ndarray:
        """``change`` but for what of the species ``x`` the change ``of``, itself, uses up."""
        spent = np.zeros(len(change))
        if x is not None:
            spent[x] = min((change if of is None else of)[x], 0)
        return change - spent

    def sign(self, x: Agent, rows: set[int] | None = None) -> int | None:
        """The sign more of ``x``, in each form it stands for, drives the reaction with: that of
        the change of its flux at steady state, whatever the rates; ``None`` where that may go
        either way or nothing changes. What the rows start from flows in and everything flows out
        at one rate, but the forms of a molecule going round (:meth:`_rounds`): more of one is more
        of them all. The flux is the least any product flows out with, for each time the reaction
        makes it. Of what the reaction holds, ``rows`` alone see more of it, and of a complex only
        those naming its molecule (more CSK{!SRC} is no more SRC for a row naming SRC alone). Of a
        product, using it up is no less of it made: more of it activates where the rows make more
        than they use, and inhibits where, that aside, less is made."""
        if self.large:
            return None
        self.lost = False
        forms, limiting, name = self._forms(x), self._limiting(), _n(x.name)
        spent = np.ones(len(self.plain[0]), bool)
        if beside := {m[0] for i in forms for m in self.species[i]} - {name}:
            named = {j for j, names in enumerate(self.rows) if name in names}
            if any(beside & names for j, names in enumerate(self.rows) if j not in named):
                if rows is None:  # used up, it is not lost; turned from form to form, it is
                    spent = self.plain[0][:, forms].sum(1) >= 0
                rows = named if rows is None else rows & named

        def one(ways: Iterable[set[int] | None]) -> int | None:
            on: set[int] = set()
            for way in ways:
                if way is None or len(on := on | way) > 1:
                    return None
            return on.pop() if on else 0

        if rows is None and any(w[forms].any() and name in {m[0] for i in np.nonzero(
                self._smallest(w > 0))[0] for m in self.species[i]} for w in self.products):
            return one(None if None in (all_, made) else all_ - {-1} | made - {1}
                       for w in limiting for all_, made in [(
                           self._flux(forms, rows, w), self._flux(forms, rows, w, spent=~spent))]
                       ) or None
        told = one(self._flux(forms, rows, w, spent=spent) for w in limiting)
        if told is None and spent.all():
            told = one(self._settled(i, rows, w) for i in forms for w in limiting)
        if told is None and self.lost:
            self.unsolved.append(x)
        return told or None

    def _settled(self, x: int, rows: set[int] | None, goal: np.ndarray) -> set[int] | None:
        """As :meth:`_flux`, of the steady states where ``goal`` flows out the slowest alone, its
        terms those in how fast each reaction runs there: the ways the reactions may run at once
        are sums of a few, each some positive amount."""
        if self._stays().any():
            return None
        net, takes, *_, row, _ = self.plain
        (m, n), shed = net.shape, self._sheds()
        rounds = np.array(self._rounds()).reshape(-1, n)
        moved, round_ = (net != 0).any(0), (rounds > 0).any(0)
        goals = np.array(self.products)
        fed = self._fed() & moved & ~round_
        goes = np.nonzero(round_)[0]
        # What each reaction, inflow and form of an amount kept (what it sheds) makes of each.
        makes = np.vstack([net, np.eye(n)[fed], *(
            shed[shed[:, i] < 0].sum(0, keepdims=True) for i in goes)]) * moved
        slower = makes @ (goals - goal).T
        least = np.hstack([makes[:, moved & ~round_], slower]).T
        least = least[(least < -_NONE).any(1)]
        ways = _kept(np.vstack([np.hstack([least, -np.eye(len(least))]), np.hstack(
            [makes[:, goes].T, np.zeros((len(goes), len(least)))])]), 400)
        if ways is None:
            self.lost = True
            return None
        ways = ways[:, :len(makes)]
        if not (ways @ makes @ goal > _NONE).any():
            return set()
        amount = np.where(round_, 0, ways @ makes)
        amount[:, goes] = ways[:, len(makes) - len(goes):]
        flows_in = rows is None and moved[x]
        turned = (takes[:, x] > 0) & np.array([rows is None or j % self.n in rows for j in row])
        after = np.arange(n) == x if flows_in else (net[turned] != 0).any(0)
        before = goal * moved != 0
        for _ in range(n):
            after = after | (net[(takes[:, after] > 0).any(1)] != 0).any(0)
            before = before | ((takes[(net[:, before] != 0).any(1)] > 0).any(0) & moved)
        on = np.nonzero(after & before & (amount > _NONE).any(0))[0]
        if flows_in and x not in on:
            return set() if x not in np.nonzero(after & before)[0] else None
        held = rounds[:, on][_each_apart(rounds[:, on])]
        at = _each_apart(held.T)
        mats = np.zeros((len(ways), len(on) + 1, len(on) + 1))
        for mat, way, of in zip(mats, ways, amount):
            each = np.diag(np.where(round_, 0, of)) - net.T @ (way[:m, None] * takes)
            for off in shed:
                each[:, off < 0] -= off[:, None] * of[off < 0]
            mat[:-1, :-1], mat[-1, :-1] = each[np.ix_(on, on)], (goal * of)[on]
            mat[:-1, -1] = -1. * (on == x) * ~round_[x] if flows_in else -(
                way[:m] * turned * takes[:, x] @ net)[on]
            mat[at, :-1] = held * of[on]
            mat[at, -1] = -held[:, on == x].sum(1) if flows_in else 0
            mat[-1, -1] = -goal[x] * flows_in
        if (signs := _det_signs(mats)) is None:
            self.lost = True
        by = np.sign(np.linalg.det(held[:, at])) if at else 1
        return signs and {int(v * by) for v in signs}

    def drives(self, k: int, xs: Iterable[Agent]) -> bool:
        """Whether row ``k``, and those it turns an enzyme with, turning faster changes at steady
        state the flux of the reaction (:meth:`sign`), or how much there is of one of ``xs`` that
        is no enzyme going round; not where another row undoes all it does (``CRE + ATP -> PCR +
        ADP`` beside ``PCR + ADP -> CRE + ATP``)."""
        rows = self.round[k]
        return self.large or any(self._flux(None, rows, w) != set() for w in self._limiting()) or (
            any(self._flux(None, rows, 0 * self.products[0], z) != set()
                for x in xs for z in self._forms(x) if not self.turned[z]))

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
        no amount kept, on the way to a product."""
        net, held = self.plain[0], amount > 0
        on, takes = np.any([w > 0 for w in self.products], 0), self.plain[1] > 0
        while (more := on | takes[(net[:, on] > 0).any(1)].any(0)).sum() > on.sum():
            on = more
        on &= ~np.any([held, *self._rounds()], 0)
        return held & np.any([held & False, *(
            (net[turn > _NONE] != 0).any(0) for turn in _kept(net[:, held].T)
            if ((turn @ net)[on] > 1e-9).any())], 0)

    def _stays(self) -> np.ndarray:
        """The forms that flow out as the one an enzyme binds things as, where that alone is made
        or removed by anything else: those it works by (:meth:`_works`)."""
        if self.stay is None:
            self.stay = np.any([self.plain[0][0] != self.plain[0][0], *(
                self._works(weighs) & ~free for weighs, free in self.freed)], 0) & ~np.any(
                    [self.plain[0][0] != self.plain[0][0], *(of > 0 for of in self._rounds())], 0)
        return self.stay

    def _limiting(self) -> list[np.ndarray]:
        """The products that may flow out the slowest: at some steady state slower than each other
        that is not always as fast."""
        if self.limits is None:
            net = np.vstack([self.plain[0], self._sheds()])
            round_ = np.any([self._stays(), *self._rounds()], 0)
            fed = self._fed() & ~round_
            flows = np.array([w @ net.T for w in self.products])  # each turn's, of each product

            def slower(i: int, others: list[int]) -> bool:
                gaps = np.column_stack([flows[i] - flows[others], np.ones(len(others))])
                spent = np.vstack([-net[:, ~fed].T, net[:, round_].T])
                got = _solved(np.append(np.zeros(len(net)), -1), A_ub=np.vstack([
                    gaps, np.column_stack([spent, np.zeros(len(spent))])]),
                    b_ub=np.zeros(len(others) + len(spent)), bounds=[(0, 1)] * (len(net) + 1))
                return got is not None and got[-1] > _NONE

            its = range(len(self.products))
            differ = [[j for j in its if j != i and (slower(i, [j]) or slower(j, [i]))]
                      for i in its]
            self.limits = [w for i, w in enumerate(self.products)
                           if not differ[i] or slower(i, differ[i])]
        return self.limits

    def _flux(self, forms: Iterable[int] | None, rows: set[int] | None, goal: np.ndarray,
              seen: int | None = None, spent: np.ndarray | None = None) -> set | None:
        """The signs of the terms of the change of how much of ``goal`` flows out, or of how much
        there is of the species ``seen``, with more of the ``forms``, or with the ``rows`` turning
        faster, counting what the rows use up of the forms only where ``spent``; ``None`` where
        there are too many to tell. By Cramer's rule each term has every
        species between turn one of the reactions taking it, or flow out, and the input one too, no
        two the same; its size is the product of these rates, so only terms of the same rates can
        cancel. What goes round flows in and out ever slower: only the terms with one such flow for
        each amount kept count."""
        net, takes, way, scale, row, _ = self.plain
        (m, n), shed = net.shape, self._sheds()
        spent = np.ones(m, bool) if spent is None else spent
        read = np.eye(n)[[] if seen is None else [seen]]  # as if a reaction told how much
        leaves = np.diag(1. * ~self._stays())
        change = np.vstack([net, shed, 0 * read, -leaves])
        takes = np.vstack([takes, shed < 0, read, leaves])
        flows = m + len(shed) + len(read)
        ways = int(way.max()) + 1

        def of(at: int, rest: np.ndarray) -> np.ndarray:
            """What a rate is the product of: a constant, and the amounts of the ``rest``."""
            return np.concatenate([np.arange(ways + 2 + n) == at, rest]).astype(np.int8)

        def rate(r: int, x: int) -> tuple[int, np.ndarray, float]:
            if r >= m:
                return r, of(ways + int(slow[r]), 0 * takes[r]), takes[r, x]
            return r, of(way[r], takes[r] - (np.arange(n) == x)), takes[r, x] * scale[r]

        moved, drive = (net != 0).any(0), []
        slow = np.append(np.zeros(flows, int), sum(self._rounds(), np.zeros(n)) > 0)
        if forms is None:
            drive = [(r, of(way[r], takes[r]), scale[r])
                     for r in range(m) if row[r] % self.n in rows]
        for x in forms or []:
            if rows is None and moved[x] and spent.all():  # it flows in
                change = np.vstack([change, np.eye(n)[x]])
                slow = np.append(slow, slow[flows + x])
                drive.append((len(change) - 1, of(ways + 2 + x, 0 * takes[0]), 1.))
            else:
                for r in np.nonzero(takes[:m, x])[0]:
                    if rows is None or row[r] % self.n in rows:
                        r, by, size = rate(r, x)
                        if not spent[r] and net[r, x] < 0:
                            change = np.vstack([change, np.where(np.arange(n) == x, 0, net[r])])
                            slow, r = np.append(slow, 0), len(change) - 1
                        drive.append((r, by, size))
        turns = {x: [rate(r, x) for r in np.nonzero(takes[:, x])[0]] for x in np.nonzero(moved)[0]}
        on = {x: (change[[r for r, *_ in its]] != 0).any(0) for x, its in turns.items()}
        after = (change[[r for r, *_ in drive]] != 0).any(0)
        before = ((goal != 0) | (np.arange(n) == seen)) & moved
        for _ in turns:
            after = after | np.any([after & False, *(on[x] for x in turns if after[x])], 0)
            before = before | np.array([x in on and (on[x] & before).any() for x in range(n)])
        between = [x for x in turns if after[x] and before[x]]
        if not between or not drive:
            return set()
        kept = [w[between] for w in self._rounds() if w[between].any()]
        # What flows in of a product is none of what the reaction makes.
        out = np.concatenate([np.zeros(flows - len(read)), read.sum(1), goal,
                              -change[flows + n:] @ goal * spent.all()])

        def summed(drive: list) -> dict[tuple, float] | None:
            """How often each product of rates is in the change, or, with nothing to ``drive`` it,
            in what all of it is divided by; ``None`` where there are too many."""
            every = sorted([*([drive] if drive else []), *(turns[x] for x in between)], key=len)
            order = [len(between) if its is drive else next(
                i for i, x in enumerate(between) if turns[x] is its) for its in every]
            picks, sizes = np.zeros((1, 0), int), np.ones(1)
            by = np.zeros((1, ways + 2 + 2 * n), np.int8)
            for its in every:
                r, each, size = (np.array(v) for v in zip(*its))
                a, b = (v.ravel() for v in np.indices((len(picks), len(its))))
                free = (picks[a] != r[b][:, None]).all(1)
                a, b = a[free], b[free]
                picks, by = np.column_stack([picks[a], r[b]]), by[a] + each[b]
                sizes = sizes[a] * size[b]
                if len(picks) > _MOST_TERMS:
                    return None
            few = slow[picks].sum(1) == (np.linalg.matrix_rank(kept) if kept else 0)
            picks, sizes, by = picks[few], sizes[few], by[few]
            terms = np.zeros((len(picks), len(every), len(every)))
            for i, at in enumerate(order):
                terms[:, :len(between), at] = change[picks[:, i]][:, between]
                if drive:
                    terms[:, -1, at] = out[picks[:, i]]
            size = np.linalg.det(terms) * sizes * (-1) ** len(between)
            by, same = np.unique(by, axis=0, return_inverse=True)
            return {tuple(map(int, of)): v for of, v in zip(by, np.bincount(same.ravel(), size))
                    if abs(v) > 1e-6}

        if (total := summed(drive)) is None:
            self.lost = True
            return None
        if len(signs := {int(np.sign(v)) for v in total.values()}) < 2:
            return signs
        whole = summed([]) or {}
        self.lost |= len(total) + len(whole) > _MOST_SHARED
        return _over(total, whole) or signs

    def _between(self, net: np.ndarray) -> np.ndarray:
        """What only the reactions ``net`` beside the steps make, using it up, and take."""
        return self._led_on(net) & ~self.made & ~(self.net[self.own] < 0).any(0)

    def stands_for(self, x: Agent) -> dict[int, set[int]]:
        """For each row ``x`` takes part in that leads to the reaction, the rows on its trails
        there, itself too."""
        if self.large:
            return {j: set(range(self.n)) for j, names in enumerate(self.rows)
                    if _n(x.name) in names}
        out: dict[int, set[int]] = {}
        for i in self._forms(x):
            for j, rows in self._from(i).items():
                out.setdefault(j, set()).update(rows)
        return out

    def _from(self, x: int) -> dict[int, set[int]]:
        """For each row more of the species ``x`` turns that leads to the reaction, the rows on its
        trails."""
        if x not in self._known:
            more = np.eye(len(self.species))[x]
            self._known[x] = known = {}
            for j in sorted(set(self.row[self.live & (self.takes[:, x] > 0)])):
                for turns, *_ in self._driven(j, more, more):
                    k = int(j % self.n)
                    if on := self._trails(j, turns, x) or (
                            {k} if x in self.acting[k] and self._trails(j, turns) else None):
                        known.setdefault(k, set()).update(on)
            if self.rest:
                known |= {j: on for j, on in self.rest._from(x).items() if j in self.apart}
        return self._known[x]

    def carried(self, j: int, k: int, by: Iterable[int], acts: Iterable[Agent]) -> bool:
        """Whether a path from row ``k`` through the rows ``by`` may stand for row ``j``: where
        those it passes before it change what ``acts`` in it (AURKB, that uses up the JAK2 binding
        what the reaction makes) or make what it takes, it working for the reaction or against it by
        nothing it does itself (no phosphatase, by another beside it using up what both take; nor
        what copies the product, by another using that up)."""
        if self.large:
            return True
        row = np.where(self.on, self.row % self.n, -1)
        some = [k, *{*by} - {j, k}]
        does, takes = (np.array([of[row == i].any(0) for i in some]) for of in (
            self.moves != 0, self.takes > 0))
        first = _closed(np.eye(len(some), dtype=bool) | (does.astype(int) @ takes.T > 0))[0]
        by = {i for i, on in zip(some, first) if on}
        net, its = self.moves[np.isin(row, [*by])], self.net[row == j]
        made, itself = (net > 0).any(0) & (its < 0).any(0), set().union(*(
            self._itself(j, i) for i in [None, *(i for x in acts for i in self.forms(x, j))]))
        product, used = np.any(self.goals, 0), (net < 0).any(0)
        # Of what it works against, the product too is to be used up.
        its = [(x, [*self.forms(x, j)]) for x in acts]
        acts = [x for x, of in its if not itself or not product[of].all() and (
            used | ~product)[of].all()]
        return (net[:, [i for x in acts for i in self._forms(x)]] < 0).any() or any(
            self.fed(x, j) & by for x in acts) or bool(made.any() and not itself)

    def _itself(self, j: int, x: int | None = None, spare: bool = True) -> set[int]:
        """The signs of what row ``j``, turned by more of the species ``x`` if any, does itself, by
        a by-product too if ``spare``: a step works for the reaction, and against it as well where,
        on another form, its row takes what the reaction makes (P of `A -> X by P`, `X ->
        A{mut:V600E}`); another with those taking on what it makes (ACKA of `ACETATE + ATP -> ACP +
        ADP`, `ACP -> ACCOA`, beside `ACETATE -> ACCOA`)."""
        if j in self.apart:
            return self.rest._itself(j, x, spare)
        its = self.live & (self.row % self.n == j) & (x is None or self.takes[:, x] > 0)
        if (self.own & (spare | ~self.idle))[its].any():  # not only clearing a by-product
            return {1, -1} if len({*map(self._loses, self.net[its & self.own])}) > 1 else {1}
        return set().union(*(
            self._told(on, x, spare) for turns in np.eye(len(its))[its]
            for on in ([turns] if x is None else self._taken_on(turns, x))))

    def _taken_on(self, turns: np.ndarray, x: int | None = None) -> list[np.ndarray]:
        """How often each reaction turns with those that turn, doing something themselves, and
        those of no step's row taking on all they make, each way that does or that they do against
        the reaction, for more of the species ``x`` (:meth:`_told`); else as they turn."""
        if (key := (turns.tobytes(), x)) not in self.taking:
            self.taking[key] = (told := self._told(turns, x)) and [on for on in self._run_on(
                turns) if told == {-1} or self._told(on, x)] or [turns]
        return self.taking[key]

    def _turn_over(self) -> None:
        """Reads each reaction beside the steps' that turns an enzyme between its forms
        (:meth:`_enzymes`) as all of each turnover it is of, as one row catalysed by it would be
        (`CKM + PCR + ADP -> CX`, `CX -> CKM + CRE + ATP` as `PCR + ADP -> CRE + ATP by CKM`), and
        one of none (`CX -> CKM + PCR + ADP`) as changing nothing; one only losing a form is of
        its rows. Of the enzyme, others see the one form they share, used up or given back
        (``moves``)."""
        at: dict[int, list] = {r: [] for r in range(len(self.net))}
        moves = self.net.copy()
        #: Of each enzyme that anything else makes or removes in one form, and binds things as it.
        self.freed: list[tuple[np.ndarray, np.ndarray]] = []
        for weighs, shared in self._enzymes():
            held = weighs > 0
            kept = abs(self.net @ weighs) <= _NONE
            free = held & (self.net[self.on & ~kept] != 0).any(0)
            bound = self.net[self.on & kept & (self.net[:, free] < 0).any(1)]
            if free.sum() == 1 and (bound[:, ~held] < 0).any(1).all():
                self.freed.append((weighs, free))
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
                    at[r] += [(on / on[r] @ self.net, rows, held) for on in some if on[r]] or [
                        (0 * self.net[r], rows, held)]
        its = [(r, nth, *of) for r, ways in at.items() for nth, of in enumerate(ways or [
            (self.net[r], frozenset(), np.zeros(len(self.species), bool))])]
        #: The rows of the turnover each reaction is read as, if any.
        self.turnover = [rows for *_, rows, _ in its]
        #: The forms of any enzyme, and what each changes for others to take, those too.
        self.turned = np.isin(np.arange(len(self.species)), [*set().union(*self.enzyme)])
        self.moves = np.array([net + moves[r] * (len(rows) > 0) for r, _, net, rows, _ in its])
        used = [held & (self.net[r] < 0) for r, *_, held in its]
        of = [r for r, *_ in its]
        for name in "takes slots scale spent way row whole on own live".split():
            setattr(self, name, getattr(self, name)[of])
        self.net, ways = np.array([net for _, _, net, *_ in its]), {}
        self.held, self.kept = [*self.held], [*self.kept]
        for i, (_, nth, _, rows, _) in enumerate(its):
            if not rows:
                continue
            if (key := (self.way[i], nth)) not in ways:
                ways[key] = len(self.held)
                self.held.append(self.held[key[0]])
                self.kept.append([*self.kept[key[0]]])
            self.way[i] = w = ways[key]
            self.kept[w] += [s for s in range(len(self.held[w])) if s not in self.kept[w] and (
                self.slots[i, s, used[i]] > 0).any()]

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

    def _passed(self, turns: np.ndarray) -> set[int]:
        """The rows of the reactions that turn, and of the turnovers they are read as."""
        return {*self.row[turns != 0].tolist()}.union(*(
            self.turnover[r] for r in np.nonzero(turns)[0]))

    def _run_on(self, turns: np.ndarray) -> list[np.ndarray]:
        """How often each reaction turns with those that turn and those of no step's row taking on
        all they make: each way, through what only rows beside make, using it up, and take, that
        does what its other rows do not alone."""
        change, rows, out = turns @ self.net, {*self.row[turns != 0].tolist()}, []
        beside = self.on & ~self.own & (self.row < self.n)
        net, on = self.net[beside], (change >= 0) & self._between(self.net[beside])
        held = on & self._turned_into(on & (change > 0), np.where(on | (net < 0), net, 0))
        use = np.nonzero(beside & (self.net[:, held] < 0).any(1) & (turns == 0))[0]
        for mode in self._modes(np.vstack([change, self.net[use]]), held):
            if mode[0] <= _NONE:
                continue
            on = turns.copy()
            on[use] += mode[1:] / mode[0]
            did = on @ self.net
            if (abs(did[(self.net[self.own] != 0).any(0)]) > _NONE).any() and not self._doing(
                    {*self.row[on > _NONE].tolist()} - rows, did):
                out.append(on)
        return out

    def _trails(self, first: int, turned: np.ndarray, x: int | None = None) -> set[int]:
        """The rows a change of the reactions of row ``first``, by how much each is ``turned``,
        passes on its way to the reaction: along each path, by what its rows, each so much faster
        or slower, change between them of what the reaction makes. None where it does not get
        there, or only to a step undoing it that is none of what the reaction makes, or making some
        of that and not the rest.

        A row is driven by what those before it change between them, the one before it some of that:
        what one of them only gives back drives nothing (S{-pS1}, back from a phosphatase, its
        kinase), nor, between two steps of the reaction, what both use up (the ICT and NAD of IDH3,
        and of IDH2 with NNT), as each asks for it (a kinase of PIP2 uses up no AKT{!PIP2}). A row
        turning as fast as before, but on other forms, hands a change on (a move of ERK in any
        state, after its kinase), to what the row making it does not drive itself. What a catalyst
        makes is told apart from what was changed before it, as how often it turns is not known
        (GSK3B{-pS9}, which AKT turns to the GSK3B{pS9} that activates it). What comes back round a
        loop to a species before, but to what the reaction makes, or to the species ``x`` more of
        which is asked after, passes the loop's rows, but ends none there; past what the reaction
        makes, changed in amount, it ends none by that alone. A row turning as fast ends no way
        there but where the last change alone does what it makes of it; any other is told with what
        takes on what it makes (:meth:`_taken_on`), where that is one way."""
        rows: set[int] = set()
        seen: set[tuple] = set()

        def lost(did: np.ndarray, gave: np.ndarray, acts: frozenset[int]) -> set[int]:
            """The sign of rows beside using up what the reaction makes, not only making less of it
            (-1), or slowed in that by what ``acts`` in one (1), which tells that alone."""
            return {-way for way in ((1, -1) if acts else (1,)) if all(self._loses(self._given(
                turns @ self.net, x, way * gave)) for turns in (
                    way * did, way * did * ~self.own, (way * did * ~self.own).clip(0)))}

        def reach(on: frozenset[int], k: int, turns: np.ndarray, did: np.ndarray, tells: bool,
                  gave: np.ndarray, ends: bool = True, by: frozenset[int] = frozenset(),
                  parts: tuple[np.ndarray, ...] = (), acts: frozenset[int] = frozenset()
                  ) -> frozenset[int]:
            """What the reaction makes that tells nothing more on this path (``by``), past it."""
            change, idle = did @ works, did @ self.idle
            # No more of a by-product's steps, only making again what of it went back, is more.
            idle *= any(idle * (change @ w) > _NONE for w in self.spare) or not self.spare
            told = {sign for of, sign in ((change, 1), (self._given(change, x, gave), -1))
                    if max([idle * sign * (len(self.goals) not in by), *(
                        of @ w * sign for i, w in enumerate(self.goals) if i not in by)]) > _NONE}
            told -= set() if self._makes(did, change, *(of @ works for of in parts)) else {1}
            gone = lost(did, gave, acts)
            if not told and not by:
                told = gone
            its = turns != 0
            if ends and (told or not (self.partly & (did > 0)).any()) and (
                    self.ends[its].any() or told and (
                    self.idle[its].any() or (self.net[
                        its & ~self.partly & ~self.other] @ aims > 0).any())):
                rows.update(*(self.round[j % self.n] for j in on))
            return frozenset(range(len(self.goals) + 1)) if gone else by

        def go(on: frozenset[int], total: np.ndarray, new: np.ndarray, did: np.ndarray,
               spent: np.ndarray, lately: np.ndarray, mine: np.ndarray,
               handed: np.ndarray | None, tells: bool, gave: np.ndarray, passed: np.ndarray,
               by: frozenset[int] = frozenset(), parts: tuple[np.ndarray, ...] = ()) -> None:
            key = (on, *(of.tobytes() for of in (total, new, did, spent, mine, gave, passed,
                                                 *parts)),
                   None if handed is None else handed.tobytes(), tells, by)
            if key in seen:
                return
            seen.add(key)
            done = self.makers and all(of & on for of in self.makers)
            told = abs(did @ self.net @ aims) > _NONE
            for k in (self.steps if done else {*self.row}) - on:
                back = None if x is None else (x, 0 if tells else max(total[x], 0) or min(
                    total[x] + max(-gave[x], 0), 0))
                driven = self._driven(k, total, new, spent, lately, back, on)
                could = np.array([turns @ self.moves for turns, *_ in driven])
                for turns, faster, acts, its in driven:
                    if faster and handed is not None and self._drives(handed, k):
                        continue
                    came_by = passed.copy()
                    came_by[[*acts]] = total[[*acts]]
                    if tells and acts:
                        turns = turns * ~((turns[:, None] * self.net * came_by < 0)[
                            :, turns @ self.net * came_by < 0].any(1) & ~(self.net @ aims).any(1))
                    way = next((way for way in (1, -1) if (turns * way >= 0).all()), 0)
                    # None faster and slower, or only making up for what was used up before it.
                    alone = not way or ((turns @ self.net * way > _NONE) & (total * way < -_NONE)
                                        ).any()
                    for turns in [turns] if alone else [
                            way * more for more in self._taken_on(way * turns)]:
                        past = on | {k, *self._passed(turns)}
                        then = turns @ self.moves
                        # What changed before a catalyst is told on the paths without it.
                        before = [0 * of if acts else of for of in (total, did, spent, gave)]
                        left, apart = before[1] + turns, (*parts, did) if acts else parts
                        # Past what the steps make, used up beside, nothing more is told of it.
                        spends = (abs((did * self.own) @ self.net @ aims) > _NONE) & aims[
                            turns * ~self.own @ self.net * total < -_NONE].any(0)
                        came = by | {*np.nonzero(told & aims[[*acts]].any(0) | (
                            not acts and spends.any()))[0].tolist()}
                        came = reach(past, k, turns, left, tells, before[3], its, came, apart, acts)
                        uses = turns * self.on * (k in self.steps)
                        go(past, before[0] + then, then, left, before[2] + uses, uses, could,
                           None if faster else mine if handed is None else handed, tells,
                           before[3], np.where(np.isin(np.arange(len(total)), [*ends]), passed,
                                               came_by), came, apart)

        aims = np.transpose(self.goals)
        # A step works for the reaction, whatever it uses up of what that makes.
        works = np.where(self.own[:, None] & (aims > 0).any(1), self.net.clip(0), self.net)
        ends = {*np.nonzero(np.any(self.goals, 0))[0].tolist()}
        for turned in self._taken_on(turned, x):
            on, start = frozenset({first, *self._passed(turned)}), turned @ self.moves
            by = reach(on, first, turned, turned, True, start)
            uses = turned * self.on * (first in self.steps)
            for tells in (True, False):
                go(on, start, start, turned, uses, uses,
                   self.moves[(self.row == first) & self.live], None, tells, start, 0 * start, by)
        return rows

    def _driven(self, k: int, change: np.ndarray, lately: np.ndarray,
                spent: np.ndarray | None = None, spent_lately: np.ndarray | None = None,
                back: tuple[int, float] | None = None, past: frozenset[int] | None = None
                ) -> list[tuple[np.ndarray, bool, frozenset[int], bool]]:
        """How row ``k`` turns on the ``change``, ``lately`` some of it, by each complex it takes
        and what it takes beside (a catalyst, on all its row takes at once: CBL degrades EGFR in
        every state): how much more each reaction turns, using up no more than the change brings,
        whether faster or slower between them, of a catalyst, the species of it that changed, and
        whether what it does of ``lately`` alone ends at what the reaction makes. But for what both
        it and the steps turned (``spent``, each reaction's turns, ``spent_lately`` of ``lately``)
        use up of that complex; and with species ``back[0]`` changed by ``back[1]``."""
        out, own = [], (self.net[(self.row == k) & self.on] < 0).any(0) & (k in self.steps)
        its = (self.row == k) & self.live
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
                for i in np.nonzero(held * (abs(total) + abs(new)))[0]:
                    for r in np.nonzero(on & (self.takes[:, i] > 0))[0]:
                        rest = self.takes[r].copy()
                        rest[i] -= 1
                        beside.setdefault(b"" if slot in self.kept[w] else rest.tobytes(), []
                                          ).append((r, i))
                for these in beside.values():
                    turns, late = np.zeros((2, len(self.net)))
                    for r, i in these:
                        turns[r] += total[i] * (by := self.scale[r] * self.slots[r, slot, i])
                        late[r] += new[i] * by
                    if (abs(then := turns @ self.moves) > _NONE).any():
                        most = max(1, *(-then[i] / total[i] for _, i in these if total[i]))
                        by = np.nonzero(held * (total if abs(held @ total) > _NONE or (
                            slot in self.kept[w]) else new))[0]
                        ends = faster or (abs(late @ self.net @ np.transpose(self.goals)) > _NONE
                                          ).any()
                        out.append((turns / most, faster, frozenset(
                            by.tolist() if slot in self.kept[w] else ()), ends))
        return out

    def _drives(self, changes: np.ndarray, k: int) -> bool:
        """Whether any of ``changes`` makes row ``k`` turn faster or slower."""
        return any((abs(changes @ held) > _NONE).any()
                   for w in {self.way[r] for r in np.nonzero(self.row == k)[0]}
                   for held in self.held[w])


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

    turns = [_turns(s) for s in over]
    writes = []
    for j, row in enumerate(over):
        taken, given = taken_and_made(row)
        new = [m for m, e in given if e > 0 and all(t.name != m.name for t in _molecules(taken))]
        subjects = _subjects(row)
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
