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

from dataclasses import dataclass
from itertools import product

import pysb

#: A site as one molecule of a pattern states it: its state (``None``: any) and bond: ``None``
#: free, ``pysb.ANY``, ``pysb.WILD``, or ``(molecule, site)`` its partner in the pattern.
Site = tuple[str | None, object]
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


def partners(rules) -> dict[tuple[str, str], set[tuple[str, str]]]:
    """Each ``(monomer, site)`` a pattern of ``rules`` bonds, to each ``(monomer, site)`` it bonds
    it to: whom a bond to any partner may join."""
    out: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for rule in rules:
        for side in (rule.reactant_pattern, rule.product_pattern):
            for cp in (cp for cp in side.complex_patterns if cp is not None):
                found = molecules(cp)
                for name, _, sites in found:
                    for site, (_, bond) in sites.items():
                        if isinstance(bond, tuple):
                            out.setdefault((name, site), set()).add((found[bond[0]][0], bond[1]))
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
    ``(monomer, 1)`` made new and ``(monomer, -1)`` taken away)."""

    name: str
    takes: tuple[list[Molecule], ...]
    makes: tuple[list[Molecule], ...]
    kept: dict[tuple[int, int], tuple[int, int]]
    changed: dict[tuple[int, int, str], tuple[Site, Site]]
    changes: dict[tuple[int, int, str], tuple[Site, Site]]
    new: frozenset[tuple[int, int]]
    gone: frozenset[tuple[int, int]]
    turns: frozenset[tuple]

    def undoes(self, other: Action) -> bool:
        """Whether this way puts back all ``other`` changes, and only that (a dissociation)."""
        return self.turns == frozenset((t[0], -t[1]) if len(t) == 2 else (*t[:2], t[3], t[2])
                                       for t in other.turns)


def actions(rule: pysb.Rule) -> list[Action]:
    """``rule``'s ways: forward, and back where it is reversible."""
    takes, makes = (tuple(molecules(cp) for cp in side.complex_patterns if cp is not None)
                    for side in (rule.reactant_pattern, rule.product_pattern))
    out = [_action(rule.name, takes, makes)]
    if rule.is_reversible:
        out.append(_action(f"{rule.name}__reverse", makes, takes))
    return out


def _action(name: str, takes: tuple, makes: tuple) -> Action:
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
            x, y = old[2].get(site, (None, pysb.WILD)), new[2].get(site, (None, pysb.WILD))
            if (carried := (_carried(x, takes[d]), _carried(y, makes[c])))[0] != carried[1]:
                changed[(d, n, site)] = changes[(c, m, site)] = (x, y)
                turns.add((old[0], site, *carried))
    new = frozenset((c, m) for c, cp in enumerate(makes) for m in range(len(cp))
                    if (c, m) not in kept)
    gone = frozenset(x for x in before if x not in kept.values())
    turns |= {(makes[c][m][0], 1) for c, m in new} | {(takes[d][n][0], -1) for d, n in gone}
    return Action(name, takes, makes, kept, changed, changes, new, gone, frozenset(turns))


def _carried(site: Site, cp: list[Molecule]) -> tuple:
    """``site`` with its partner as the monomer and site it joins, to compare across a rule."""
    state, bond = site
    return state, (cp[bond[0]][0], bond[1]) if isinstance(bond, tuple) else bond


@dataclass(frozen=True)
class Token:
    """What one way of a rule (``origin``) leaves that another may read: a complex as the way
    makes it (``sign`` 1) or as it found it (``-1``), with the value each site it changes holds on
    the other side (``marks``, by molecule and site), and the molecules it makes new or takes away
    (``whole``)."""

    sign: int
    complex: list[Molecule]
    marks: dict[tuple[int, str], Site]
    whole: frozenset[int]
    origin: Action


def tokens(way: Action) -> list[Token]:
    """What ``way`` leaves: each complex it makes, and each it takes, holding a change."""
    out = [Token(1, cp, {(m, s): v[0] for (e, m, s), v in way.changes.items() if e == c},
                 frozenset(m for e, m in way.new if e == c), way) for c, cp in enumerate(way.makes)]
    out += [Token(-1, cp, {(n, s): v[1] for (e, n, s), v in way.changed.items() if e == d},
                  frozenset(n for e, n in way.gone if e == d), way) for d, cp in enumerate(way.takes)]
    return [t for t in out if t.marks or t.whole]


def drives(t: Token, way: Action) -> bool:
    """Whether ``way`` reads ``t``: some glueing of ``t``'s complex with one ``way`` takes holds a
    molecule of its ``whole``, or a marked site ``way`` reads in a value its mark refutes, unless
    ``way`` turns it to the mark itself: putting back what made it, or making it alike. A molecule
    made new is no way into a way undoing the one that made it (``T increases M``, then ``M is
    degraded``), nor one taken away into a way taking it away alike (two degradations of it)."""
    return any(_reads(t, way, d, pairs) for d, pairs in _glueings(t.complex, way))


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


def reaches(t: Token, way: Action) -> bool:
    """Whether ``way`` takes what ``t`` changed, however it reads it: a molecule of its ``whole``
    or a marked site."""
    return any(p in t.whole or any(at == p and s in way.takes[d][q][2] for at, s in t.marks)
               for d, pairs in _glueings(t.complex, way) for p, q in pairs.items())


def _reads(t: Token, way: Action, d: int, pairs: dict[int, int]) -> bool:
    taken = way.takes[d]
    return any(
        p in t.whole and not ((d, q) in way.gone and (
            way.undoes(t.origin) if t.sign > 0 else way.turns == t.origin.turns))
        or any(at == p and s in taken[q][2] and not agree(mark, taken[q][2][s]) and not (
            (d, q, s) in way.changed and agree(way.changed[(d, q, s)][1], mark))
            for (at, s), mark in t.marks.items())
        for p, q in pairs.items())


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
                         frozenset(at[key[p]] for p in t.whole if key[p] in at), t.origin))
    return out
