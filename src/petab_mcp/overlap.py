"""Overlaps of PySB patterns, and the influence of one rule on another read off them, as Kappa's
influence map reads it, with no network expanded.

PySB's own matcher (:func:`pysb.pattern.match_complex_pattern`) asks whether one pattern holds
another, so it needs species: a rule taking ``M(S1='p')`` never fires on a pattern ``M()``. Two
patterns *overlap* where one molecule could match both. :func:`glue` finds the least such
identification of their molecules from a pair of them, extending it along the bonds both state; a
state, a bond, a partner or a compartment they state apart refutes it. A rule's action
(:class:`Action`) pairs each product molecule with the reactant molecule it carries over, as
BioNetGen does, by type and in order: the sites whose state or bond changes, the molecules made new
and those taken away.

One rule *raises* another (:func:`influence`) where a glueing of what it makes with what the other
takes holds a molecule it makes new, or a site it changes from a value the other refuses; it
*lowers* it where a glueing of what both take holds a molecule it takes away, or a site it changes
to a value the other refuses. A site the other rule turns to that value itself is no way in: a
phosphatase entered through what the kinase phosphorylated only puts it back, and a second kinase
of that site only competes for what both make the same."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import product

import pysb

#: A site as one molecule of a pattern states it: its state (``None``: any) and bond: ``None``
#: free, ``pysb.ANY``, ``pysb.WILD``, or ``(molecule, site)`` its partner in the pattern.
Site = tuple[str | None, object]
#: A site a pattern leaves out.
UNSTATED: Site = (None, pysb.WILD)
#: A molecule of a pattern: its monomer, its compartment (``None``: any) and its sites.
Molecule = tuple[str, str | None, dict[str, Site]]


def molecules(cp: pysb.ComplexPattern) -> list[Molecule]:
    """``cp``'s molecules, each bond as the partner it joins (a bond stated at one end alone as
    any)."""
    ends: dict[int, list[tuple[int, str]]] = {}
    for i, mp in enumerate(cp.monomer_patterns):
        for site, value in mp.site_conditions.items():
            if isinstance(bond := _split(value)[1], int):
                ends.setdefault(bond, []).append((i, site))
    out = []
    for i, mp in enumerate(cp.monomer_patterns):
        sites = {}
        for site, value in mp.site_conditions.items():
            state, bond = _split(value)
            if isinstance(bond, int):
                other = [end for end in ends[bond] if end != (i, site)]
                bond = other[0] if other else pysb.ANY
            sites[site] = (state, bond)
        where = mp.compartment or cp.compartment
        out.append((mp.monomer.name, where.name if where else None, sites))
    return out


def partners(model: pysb.Model) -> dict[tuple[str, str], set[tuple[str, str]]]:
    """Each ``(monomer, site)`` a rule of ``model`` bonds, to each ``(monomer, site)`` it bonds it
    to: whom a bond to any partner may join. A site no rule bonds, its complex seeded (``K{!X}``),
    joins the monomer INDRA names it after."""
    out: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for rule in model.rules:
        for side in (rule.reactant_pattern, rule.product_pattern):
            for cp in (cp for cp in side.complex_patterns if cp is not None):
                found = molecules(cp)
                for name, _, sites in found:
                    for site, (_, bond) in sites.items():
                        if isinstance(bond, tuple):
                            out.setdefault((name, site), set()).add((found[bond[0]][0], bond[1]))
    for m in model.monomers:
        for site in set(m.sites) - m.site_states.keys() - {s for name, s in out if name == m.name}:
            if ends := {(p.name, back) for p in model.monomers if p.name.lower() == site
                        and (back := m.name.lower()) in p.sites}:
                out[(m.name, site)] = ends
    return out


def _split(value) -> Site:
    """A site condition as ``(state, bond)``: a state alone is free, as BioNetGen reads it."""
    if isinstance(value, tuple):
        return value
    return (value, None) if isinstance(value, str) else (None, value)


def agree(a: Site, b: Site, partners: tuple[str, str] | None = None) -> bool:
    """Whether one site may hold both ``a`` and ``b``: no state both state differs, and neither
    is free where the other is bound. ``partners``, the monomers each bond joins, also refutes
    bonds to partners of two kinds or sites."""
    if a[0] is not None and b[0] is not None and a[0] != b[0]:
        return False
    x, y = a[1], b[1]
    if x is pysb.WILD or y is pysb.WILD:
        return True
    if x is None or y is None:
        return x is y
    if isinstance(x, tuple) and isinstance(y, tuple):
        return x[1] == y[1] and (partners is None or partners[0] == partners[1])
    return True


def glue(a: list[Molecule], b: list[Molecule], i: int, j: int) -> dict[int, int] | None:
    """The least identification of ``a``'s molecules with ``b``'s that holds ``a[i]`` as
    ``b[j]``, under which one complex matches both; ``None`` where none does."""
    pairs: dict[int, int] = {}
    todo = [(i, j)]
    while todo:
        p, q = todo.pop()
        if pairs.get(p) == q:
            continue
        if p in pairs or q in pairs.values():
            return None
        (name, where, sites), (other, there, theirs) = a[p], b[q]
        if name != other or where and there and where != there:
            return None
        pairs[p] = q
        for site in sites.keys() & theirs.keys():
            x, y = sites[site], theirs[site]
            joined = (a[x[1][0]][0], b[y[1][0]][0]) if isinstance(x[1], tuple) and isinstance(
                y[1], tuple) else None
            if not agree(x, y, joined):
                return None
            if joined:
                todo.append((x[1][0], y[1][0]))
    return pairs


@dataclass(frozen=True)
class Action:
    """One way of a rule: what it takes and makes, each complex as its :func:`molecules`; for
    each product molecule ``(complex, molecule)`` carried over, the reactant molecule it was
    (``kept``); the sites it changes, by reactant molecule and by product molecule, each to
    ``(before, after)``; the molecules it makes new and takes away; and all of it by monomer
    (``turns``: ``(monomer, site, before, after)``, a partner as the monomer and site it joins,
    ``(monomer, 1)`` made new and ``(monomer, -1)`` taken away); and the states, ``(monomer, site,
    state)``, a molecule does not start in that it makes one new in (``sets``) and takes one away
    in (``holds``)."""

    name: str
    takes: tuple[list[Molecule], ...]
    makes: tuple[list[Molecule], ...]
    kept: dict[tuple[int, int], tuple[int, int]]
    changed: dict[tuple[int, int, str], tuple[Site, Site]]
    changes: dict[tuple[int, int, str], tuple[Site, Site]]
    new: frozenset[tuple[int, int]]
    gone: frozenset[tuple[int, int]]
    turns: frozenset[tuple]
    sets: frozenset[tuple[str, str, str]]
    holds: frozenset[tuple[str, str, str]]

    def undoes(self, other: Action, beside: bool = False) -> bool:
        """Whether this way puts back all ``other`` changes, as it found it, and only that (a
        dissociation; not ``ES -> E + S{pS1}`` after ``E + S -> ES``, nor `F + S{pS1} -> FS` after
        `FS -> F + S{-pS1}`, nor `B -> A` after `A + A -> B`), or, ``beside``, making more
        beside, none of what it puts back (PI3K's `PIP2 -> PIP3 + H` after PTEN's `PIP3 -> PIP2`;
        not `N -> M + M` after `M -> N`)."""
        def gone(a: Action) -> Counter:
            return Counter(a.takes[c][m][0] for c, m in a.gone)

        def new(a: Action) -> Counter:
            return Counter(a.makes[c][m][0] for c, m in a.new)

        def alike(t: tuple, u: tuple) -> bool:  # an unwritten state as any (`B` of `A + B -> A:B`)
            return t == u or len(t) == len(u) == 4 and t[:2] == u[:2] and all(
                agree(x, y) for x, y in zip(t[2:], u[2:]))

        back = [(t[0], -t[1]) if len(t) == 2 else (*t[:2], t[3], t[2]) for t in other.turns]
        more = {t for t in self.turns if not any(alike(b, t) for b in back)}
        return self.sets == other.holds and self.holds == other.sets and all(
            any(alike(b, t) for t in self.turns) for b in back) and gone(self) == new(other) and (
            all(len(t) == 2 and t[1] > 0 for t in more) and gone(other) <= new(self)
            and not (new(self) - gone(other)).keys() & gone(other).keys() if beside
            else not more and gone(other) == new(self))


def actions(rule: pysb.Rule) -> list[Action]:
    """``rule``'s ways: forward, and back where it is reversible."""
    from .mechanisms import default_state

    sides = [[cp for cp in side.complex_patterns if cp is not None]
             for side in (rule.reactant_pattern, rule.product_pattern)]
    takes, makes = (tuple(map(molecules, cps)) for cps in sides)
    starts = {mp.monomer.name: default_state(mp.monomer)
              for cps in sides for cp in cps for mp in cp.monomer_patterns}
    out = [_action(rule.name, takes, makes, starts)]
    if rule.is_reversible:
        out.append(_action(f"{rule.name}__reverse", makes, takes, starts))
    return out


def _action(name: str, takes: tuple, makes: tuple, starts: dict[str, dict]) -> Action:
    before = [(c, m) for c, cp in enumerate(takes) for m in range(len(cp))]
    kept: dict[tuple[int, int], tuple[int, int]] = {}
    for c, cp in enumerate(makes):
        for m, (monomer, _, _) in enumerate(cp):
            if was := next((x for x in before if x not in kept.values()
                            and takes[x[0]][x[1]][0] == monomer), None):
                kept[(c, m)] = was
    changed, changes, turns = {}, {}, set()
    for (c, m), (d, n) in kept.items():
        old, new = takes[d][n], makes[c][m]
        for site in old[2].keys() | new[2].keys():
            x, y = old[2].get(site, UNSTATED), new[2].get(site, UNSTATED)
            if (carried := (_carried(x, takes[d]), _carried(y, makes[c])))[0] != carried[1]:
                changed[(d, n, site)] = changes[(c, m, site)] = (x, y)
                turns.add((old[0], site, *carried))
    new = frozenset((c, m) for c, cp in enumerate(makes) for m in range(len(cp))
                    if (c, m) not in kept)
    gone = frozenset(x for x in before if x not in kept.values())
    turns |= {(makes[c][m][0], 1) for c, m in new} | {(takes[d][n][0], -1) for d, n in gone}
    sets, holds = (frozenset(
        (name, site, state) for c, m in some for name, _, sites in [side[c][m]]
        for site, (state, _) in sites.items() if state not in (None, starts[name][site]))
        for side, some in ((makes, new), (takes, gone)))
    return Action(name, takes, makes, kept, changed, changes, new, gone, frozenset(turns), sets,
                  holds)


def _carried(site: Site, cp: list[Molecule]) -> tuple:
    """``site`` with its partner as the monomer and site it joins, to compare across a rule."""
    state, bond = site
    return state, (cp[bond[0]][0], bond[1]) if isinstance(bond, tuple) else bond


@dataclass(frozen=True)
class Token:
    """What one way of a rule (``origin``) leaves that another may read: a complex as the way
    makes it (``sign`` 1) or as it found it (``-1``), with the value each site it changes holds on
    the other side (``marks``, by molecule and site), and the molecules it makes new or takes away
    (``whole``). ``supplied``: of each molecule the path to it changed before, the states on the
    other side of those changes, ``None`` where made new or taken away whole."""

    sign: int
    complex: list[Molecule]
    marks: dict[tuple[int, str], Site]
    whole: frozenset[int]
    origin: Action
    supplied: dict[int, dict[str, str] | None] = field(default_factory=dict)


def tokens(way: Action, entered: dict[tuple[int, int], dict[str, str] | None] = {}) -> list[Token]:
    """What ``way`` leaves: each complex it makes, and each it takes, holding a change. A way
    driven by the molecules ``entered`` it takes (:func:`drives`) leaves no less of them: what
    supplies them is used up, never more than supplied. Driven by the state a molecule is in, what
    it leaves less of is that molecule in the state it was supplied from: IkB, phosphorylated to be
    degraded, not the active K an inhibitor turns off and a protease degrades."""
    whole = {at for at, states in entered.items() if states is None}
    out = [Token(1, cp, {(m, s): v[0] for (e, m, s), v in way.changes.items() if e == c},
                 frozenset(m for e, m in way.new if e == c), way,
                 {m: entered[was] for (e, m), was in way.kept.items() if e == c and was in entered})
           for c, cp in enumerate(way.makes)]
    for d, cp in enumerate(way.takes):
        before = [(name, where, sites | {s: (state, sites.get(s, UNSTATED)[1]) for s, state in (
            entered.get((d, n)) or {}).items()}) for n, (name, where, sites) in enumerate(cp)]
        out.append(Token(-1, before, {(n, s): v[1] for (e, n, s), v in way.changed.items()
                                      if e == d and (e, n) not in whole},
                         frozenset(n for e, n in way.gone - whole if e == d), way,
                         {n: {s: v[0] for s, v in cp[n][2].items() if s in states and v[0]}
                          for (e, n), states in entered.items() if e == d and states}))
    return [t for t in out if t.marks or t.whole]


def drives(t: Token, way: Action, last: bool = True
           ) -> dict[tuple[int, int], dict[str, str] | None]:
    """The molecules ``way`` takes that it reads ``t`` in, each ``None`` as one of ``t``'s
    ``whole``, else every state ``t`` knows of it, on the other side of what the path changed: some
    glueing of ``t``'s complex with one ``way`` takes holds a molecule of its ``whole``, or a
    marked site ``way`` reads in a value its mark refutes, unless ``way`` turns it to the mark
    itself: putting back what made it, or making it alike; changing no other molecule but where
    ``way`` is the ``last`` row's, whose turning it back the row making it drives by its direct
    effect (not `HK{pH1} + RR -> HK{-pH1} + RR{pD1}`, a relay on the way). A molecule made new is no
    way into a way undoing the one that made it (``T increases M``, then ``M is degraded``), nor
    one taken away into a way taking it away alike: to make all ``way`` makes (two converters, not
    LDH's `PYR + NADH -> LAC + NAD` into MDH1's `OAA + NADH -> MAL + NAD`), or both nothing (two
    degradations)."""
    return {(d, q): states for d, pairs in _glueings(t.complex, way)
            for q, states in _reads(t, way, d, pairs, last).items()}


def carry(t: Token, way: Action) -> list[Token]:
    """``t`` as ``way`` leaves it where ``way`` takes it without reading it and changes what it
    takes otherwise, its marks kept: a phosphorylation moved with its molecule, a partner bound to
    it. Each complex of what ``way`` makes that holds a mark."""
    out = []
    for d, pairs in _glueings(t.complex, way):
        touched = {key for key in way.changed if key[0] == d and key[1] in pairs.values()}
        if touched and not _reads(t, way, d, pairs) and not any(
                (d, q) in way.gone for q in pairs.values()) and not any(
                (d, pairs[p], s) in touched for p, s in t.marks if p in pairs):
            out += _rewrite(t, way, d, pairs)
    return out


def _glueings(a: list[Molecule], way: Action):
    """Each glueing of ``a`` with a complex ``way`` takes, as ``(complex, pairs)``."""
    for d, taken in enumerate(way.takes):
        for i, j in product(range(len(a)), range(len(taken))):
            if a[i][0] == taken[j][0] and (pairs := glue(a, taken, i, j)) is not None:
                yield d, pairs


def reaches(t: Token, way: Action) -> set[str]:
    """The molecules ``way`` takes as ``t`` changed them, however it reads them: one of its
    ``whole`` or with a marked site."""
    return {t.complex[p][0] for d, pairs in _glueings(t.complex, way) for p, q in pairs.items()
            if p in t.whole or any(at == p and s in way.takes[d][q][2] for at, s in t.marks)}


def _changed_sites(way: Action) -> set[tuple[str, str]]:
    return {(way.takes[c][m][0], s) for c, m, s in way.changed}


def made_alike(w: Action, o: Action) -> bool:
    """Whether ``w`` makes new every molecule ``o`` makes new, in its states."""
    return all(any(glue(w.makes[c], o.makes[e], m, n) is not None for c, m in w.new)
               for e, n in o.new)


def _reads(t: Token, way: Action, d: int, pairs: dict[int, int], last: bool = True
           ) -> dict[int, dict | None]:
    taken = way.takes[d]
    mine, theirs = ({w.makes[c][m][0] for c, m in w.new} for w in (way, t.origin))
    read = {q: {s: mark for (at, s), mark in t.marks.items() if at == p and s in taken[q][2]
                and not agree(mark, taken[q][2][s]) and not (
                    (d, q, s) in way.changed and agree(way.changed[(d, q, s)][1], mark) and (
                        made_alike(t.origin, way) if t.sign < 0
                        else t.origin.undoes(way, True) if last
                        else not _changed_sites(way) - _changed_sites(t.origin) and all(
                            (d, q, x) in way.changed and agree(way.changed[(d, q, x)][1], v)
                            for (at, x), v in t.marks.items() if at == p)))}
            for p, q in pairs.items()}
    out = {q: None if (was := t.supplied.get(p, {})) is None else {
        s: state for s, (state, _) in [*t.complex[p][2].items(), *(
            (s, mark) for (at, s), mark in t.marks.items() if at == p)] if state} | was
        for p, q in pairs.items() if read[q]}
    return out | {q: None for p, q in pairs.items() if p in t.whole and not (
        (d, q) in way.gone and (way.undoes(t.origin, True) if t.sign > 0 else (
            way.new and made_alike(t.origin, way)) or not (
            mine | theirs | way.changed.keys() | t.origin.changed.keys())))}


def _rewrite(t: Token, way: Action, d: int, pairs: dict[int, int]) -> list[Token]:
    """``t``'s complex glued as ``pairs`` with ``way``'s reactant complex ``d``, after ``way``:
    each product molecule over the token molecule it was, the token's sites ``way`` leaves
    unstated kept, as each complex holding a mark."""
    image = {q: (c, m) for (c, m), (e, q) in way.kept.items() if e == d}
    key = {p: ("way", *image[pairs[p]]) if p in pairs else ("token", p)
           for p in range(len(t.complex))}
    sites: dict[tuple, dict[str, tuple]] = {}
    named: dict[tuple, tuple[str, str | None]] = {}
    for p, (name, where, theirs) in enumerate(t.complex):
        named[key[p]] = (name, where)
        sites[key[p]] = {s: (v[0], ("at", key[v[1][0]], v[1][1]) if isinstance(v[1], tuple)
                             else v[1]) for s, v in theirs.items()}
    for c, cp in enumerate(way.makes):
        for m, (name, where, theirs) in enumerate(cp):
            k = ("way", c, m)
            named[k] = (name, where or named.get(k, (None, None))[1])
            sites.setdefault(k, {}).update({s: (v[0], ("at", ("way", c, v[1][0]), v[1][1])
                                                    if isinstance(v[1], tuple) else v[1])
                                            for s, v in theirs.items()})
    for k, theirs in sites.items():  # a bond the way broke at one end is broken at both
        for s, (state, bond) in theirs.items():
            if isinstance(bond, tuple) and sites.get(bond[1], {}).get(bond[2], (None, None))[1] != (
                    "at", k, s):
                theirs[s] = (state, None)
    out = []
    marked = {key[p] for p, _ in t.marks} | {key[p] for p in t.whole}
    left = set(sites)
    while left:
        part, todo = set(), [left.pop()]
        while todo:
            part.add(k := todo.pop())
            todo += [v[1][1] for v in sites[k].values()
                     if isinstance(v[1], tuple) and v[1][1] not in part]
        left -= part
        if not part & marked:
            continue
        order = sorted(part, key=repr)
        at = {k: i for i, k in enumerate(order)}
        cp = [(named[k][0], named[k][1], {s: (v[0], (at[v[1][1]], v[1][2]) if isinstance(
            v[1], tuple) else v[1]) for s, v in sites[k].items()}) for k in order]
        out.append(Token(t.sign, cp, {(at[key[p]], s): v for (p, s), v in t.marks.items()
                                      if key[p] in at},
                         frozenset(at[key[p]] for p in t.whole if key[p] in at), t.origin,
                         {at[key[p]]: was for p, was in t.supplied.items() if key[p] in at}))
    return out
