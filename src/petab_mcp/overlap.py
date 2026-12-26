"""PySB patterns as molecules bonded to each other, and whether one complex matches two.

PySB's own matchers (:mod:`pysb.pattern`) miss species where a pattern states a site bound or not
(``M(S1=('p', WILD))``) beside another; :func:`glue` finds the least identification of two patterns'
molecules from a pair of them, extending it along the bonds both state; a state, a bond, a partner
or a compartment they state apart refutes it."""

from __future__ import annotations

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


def holds(species: list[Molecule], pattern: list[Molecule]) -> int:
    """How often ``species``, written in full, holds ``pattern``: once for each of its molecules
    the pattern's first may be."""
    return sum((pairs := glue(pattern, species, 0, j)) is not None and len(pairs) == len(pattern)
               for j in range(len(species)))
