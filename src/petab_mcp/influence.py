"""The signs a joint binding's rows (:data:`statements.JOIN`) drive the row joined last with,
read off each row's own rules, no network expanded.

Each row is built alone by mass action (the library's own entry where it has one, else INDRA's
default, else a basal step), its rules read as ways (:mod:`overlap`). A row changing a site the
last row changes drives it by direct effect: up turning the site as the last row does, or making
the molecule new or taking it away as it does, down putting it back. Every row drives it along
paths through the rows too, each row once: what a way leaves drives a way that reads it in a state
it refutes, to the last row or a row's direct effect; each signs the row by the product of its
steps. What a way leaves is no way into one putting it back as it was, nor, through ways each
converting what it reads one for one, into the last row reading what the row took as it took it; and
a way leaves no less of a molecule whose supply drives it.
One path of a sign supports that sign, as INDRA's model checker holds a statement supported by one
path; a row with paths of both is unsigned."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from functools import cache
from itertools import count, product

import pysb
from indra.assemblers.pysb.assembler import _n, get_monomer_pattern
from indra.statements import (
    ActivityCondition, Agent, BoundCondition, Complex, Conversion, ModCondition, SelfModification,
    Statement,
)

from .errors import MechanismError
from .overlap import (
    UNSTATED, Action, Token, _action, _split, actions, agree, drives, glue, made_alike, molecules,
    partners, tokens,
)
from .statements import JOIN, rows_key

_known: dict[tuple, tuple] = {}


def signs(over: tuple[Statement, ...], rows: list[str]) -> tuple[frozenset[int], ...]:
    """For each of ``over``'s rows, prefixed ``rows``, the signs it drives the last row with (see
    the module docstring); empty where nothing leads there. The last row drives itself up."""
    return _once(_signs, over, rows)[0]


def reached(over: tuple[Statement, ...], rows: list[str], x: Agent
            ) -> dict[int, tuple[frozenset[int], frozenset[int]]]:
    """What more of ``x`` drives: each row taking part in it from which a path leads to the last,
    with the signs of those paths, and the rows on them (the last itself aside)."""
    return _once(_signs, over, rows)[1](x)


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


def _once(find, over: tuple[Statement, ...], *more) -> tuple:
    """``find(over, *more)``, found once per chain."""
    if (key := (find.__name__, rows_key(over))) not in _known:
        if len(_known) > 512:
            _known.clear()
        _known[key] = find(over, *more)
    return _known[key]


def _found_feeds(over: tuple[Statement, ...]) -> tuple:
    """What :func:`given_back` and :func:`feeders` say of a chain ``over``, its rows read as one
    (:func:`_chained`)."""
    from .constraints import _subject
    from .mechanisms import _bound_both, _compatible, _feeds, _given, _one, _roles
    from .statements import taken_and_made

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
        in a form ``k`` takes; ``k`` no nearer the last row."""
        far = near.get(k, end + 1) >= near.get(j, end + 1)
        if not feeds[(k, j)] or not far:
            return set()
        if len(sides[k][0]) < 2 or sum(e > 0 for _, e in sides[j][1]) < 2:
            return set()
        return {_n(x.name) for x, e in sides[j][1] if e > 0 and any(
            _compatible(x, t, set()) for t in sides[k][0] if t.name == x.name)}

    returned = {(j, k): names for j in range(len(over)) for k in range(end) if j != k
                if (names := carried(j, k))}
    return returned, feeds


def _conserved(ways: list[Action]) -> frozenset[str]:
    """The molecules some conservation law of ``ways`` weighs: a weight on each molecule, none
    negative, whose sum no way changes, and none on what they take but none makes (NAD and NADH of
    `PYR + NADH -> LAC + NAD` beside `G3P + NAD -> BPG + NADH`; not M of `M -> N + N` beside
    `N -> M`, nor of `N + Z -> M + M` beside `M -> N`, Z paying for the second M), by double
    description."""
    nets = []
    for w in ways:
        net = Counter(m[0] for cp in w.makes for m in cp)
        net.subtract(m[0] for cp in w.takes for m in cp)
        nets.append(net)
    made = {m[0] for w in ways for cp in w.makes for m in cp}
    laws = [{x: 1} for x in sorted({x for net in nets for x in net} & made)]
    for net in nets:
        def dot(law: dict) -> int:
            return sum(v * net[x] for x, v in law.items())

        up, down = [g for g in laws if dot(g) > 0], [g for g in laws if dot(g) < 0]
        laws = [g for g in laws if not dot(g)]
        for p, q in product(up, down):
            law = Counter({x: -dot(q) * v for x, v in p.items()})
            law.update({x: dot(p) * v for x, v in q.items()})
            if not any(g.keys() <= law.keys() for g in laws):
                laws.append(dict(law))
    return frozenset(x for law in laws for x in law)


def _signs(over: tuple[Statement, ...], rows: list[str]) -> tuple:
    from .mechanisms import (
        BASAL, INDRA_DEFAULT, MASS_ACTION, REGISTRY, _emit, _roles, _state_unwritten,
        default_state,
    )

    binding = JOIN.join(rows)
    back = _roles(over)[0]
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
        alone = {p: rules for p in (MASS_ACTION, INDRA_DEFAULT, BASAL)
                 if (type(s).__name__, p) in REGISTRY and (rules := _alone(s, p, rows[i]))}
        policy = next((p for p, rules in alone.items()
                       if all(named.get(r, (None, e))[1] == e for r, e in rules.items())), None)
        if policy is None and alone:
            twin = next(named[r][0] for rules in alone.values() for r in rules if r in named)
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
        named |= {r: (rows[i], e) for r, e in alone[policy].items() if r not in named}
    # Built, not assembled: a rule two rows build alike is built once (:func:`_alone`), where a
    # model would refuse the later row's constant as read by nothing.
    model, emissions, *_ = _emit([(*b, None, None) for b in built], {}, REGISTRY)
    _complete(model)
    _whole(model)
    end = len(over) - 1
    forward = [_forward([w for rule in e.rules for w in actions(model.rules[rule])])
               for e in emissions]
    turning = {i for i, of in back.items() if end in of and _puts_back(
        [over[k] for k in back if back[k] == of], [over[k] for k in of])}
    direct = [frozenset() if i == end else _direct(forward[i], forward[end]) | (
        {-1} if i in turning else set()) for i in range(len(over))]
    @cache
    def kept(via: tuple[int, ...]) -> frozenset[str]:
        return _conserved([w for j in via for w in forward[j]])

    def returns(t: Token, took: tuple, via: tuple) -> bool:
        """Whether ``t`` gives back a molecule some conservation law holds as a row ``took`` it,
        ``(complex, molecule)``, sites it leaves unwritten as the model starts them."""
        def started(x, y) -> bool:
            start = default_state(model.monomers[x[0]])
            return all(site in y[2] or v[0] in (None, start.get(site)) and v[1] in (
                None, pysb.WILD) for site, v in x[2].items())
        return t.sign > 0 and any(
            t.complex[p][0] in kept(via) and glue(cp, t.complex, m, p) is not None
            and started(t.complex[p], cp[m])
            for p in t.whole | {p for p, _ in t.marks} for cp, m in took)

    def walk(frontier: list[Token], seen: frozenset[int], took: tuple = (), via: tuple = ()
             ) -> tuple[set[int], set[int]]:
        """The signs of the paths from ``frontier`` to the last row, and the rows they drive on the
        way, each through a row once: into a row reading a token, on from what that row leaves;
        ending in the last row, or, going on too, by its direct effect in a row changing what the
        last row changes; through a way back, into no row it turns back but the last
        (:func:`start`). A path of what its rows make gives a row nothing
        of a molecule conserved back as its row ``took`` it (:func:`_conserved`): it can bring back
        no more (LDH's NAD, turned back into NADH by GAPDH, for MDH1; E of `E + S2 -> ES2`, `ES2 ->
        E + P2`)."""
        steps = [into(j, frontier, seen, took, via) for j in set(range(len(over))) - seen]
        return {s for found, _ in steps for s in found}, {j for _, by in steps for j in by}

    def into(j: int, frontier: list[Token], seen: frozenset[int], took: tuple = (),
             via: tuple = (), each: bool = False) -> tuple[set[int], set[int]]:
        """:func:`walk`, on through row ``j`` first, taking ``each`` complex on its own (S of `S
        binds S`, which more S holds back)."""
        found, by = set(), set()
        for t in frontier:
            read = [drives(t, way, j == end) for way in forward[j]]
            if not any(read) or returns(t, took, via) and any(  # as the reader takes it too
                    glue(cp, way.takes[d], m, q) is not None
                    for way, r in zip(forward[j], read) for d, q in r for cp, m in took):
                continue
            if j == end:
                if not (via and turning.issuperset(via) and any(
                        (d, q) in way.gone or any(c[:2] == (d, q) for c in way.changed)
                        for way, r in zip(forward[j], read) for d, q in r)):
                    found.add(t.sign)
                continue
            # Converted on, not read as a catalyst (E{!S} of `P -> S by E{!S}`).
            on = all((d, q) in way.gone or any(c[:2] == (d, q) for c in way.changed)
                     for way, r in zip(forward[j], read) for d, q in r)
            ways, on_them = walk(
                [x for way, r in zip(forward[j], read)
                 for e in ({c for c, _ in r} if each else (None,))
                 for x in tokens(way, {at: was for at, was in r.items() if e in (None, at[0])})],
                seen | start(j),
                *((took + taken(j), via + (j,)) if on and t.sign > 0 else (taken(j), (j,))))
            found |= {t.sign * y for y in direct[j] | ways}
            by |= {j, *on_them} if direct[j] or ways else set()
        return found, by

    def start(i: int) -> frozenset[int]:  # a way back walks into no row it turns back but the last
        return frozenset({i, *back.get(i, ())} - {end})

    def taken(i: int) -> tuple:
        return tuple((w.takes[c], m) for w in forward[i]
                     for c, m in w.gone | {(c, m) for c, m, _ in w.changed})

    rows_found = tuple(frozenset({1}) if i == end else direct[i] | walk([
        t for w in forward[i] for t in tokens(w)], start(i), taken(i), (i,))[0]
                       for i in range(len(over)))

    def more(x: Agent) -> dict[int, tuple[frozenset[int], frozenset[int]]]:
        """:func:`reached` of ``x``."""
        cp = pysb.as_complex_pattern(get_monomer_pattern(model, x))
        made = _action("", (), (molecules(cp),), {m.name: default_state(m) for m in model.monomers})
        got = {j: into(j, tokens(made), frozenset(), each=True) for j in range(len(over))}
        return {j: (frozenset(found), frozenset(by)) for j, (found, by) in got.items() if found}

    return rows_found, more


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


def _forward(ways: list[Action]) -> list[Action]:
    """``ways`` but those undoing one before them (a binding's dissociation)."""
    return [w for k, w in enumerate(ways) if not any(w.undoes(o) for o in ways[:k])]


def _puts_back(mine: list[Statement], theirs: list[Statement]) -> bool:
    """Whether the rows ``mine`` take between them just what ``theirs`` make, and make just what
    they take, as both are written (`F + S{pS1} -> FS`, `FS -> F + S{-pS1}` beside `K
    phosphorylates S at S1`; not `A -> X` beside `X -> A{mut:V600E}`, which takes any A)."""
    from .mechanisms import _bound_both, _states

    def form(a: Agent) -> tuple:
        return a.name, frozenset((k, v) for k, v in _states(a).items() if v)

    def ends(rows: list[Statement]) -> tuple[set, set]:
        took, gave = set(), set()
        for taken, made in map(_bound_both, rows):
            took |= set(map(form, taken))
            gave |= {form(a) for a, e in made if e > 0}
        return took - gave, gave - took

    took, gave = ends(theirs)
    return bool(took and gave) and ends(mine) == (gave, took)


def _direct(mine: list[Action], last: list[Action]) -> frozenset[int]:
    """The ways a row whose ``mine`` change what the last row's ``last`` change drives that
    change: ``1`` changing a site as they do or making the molecule new as they make it, and all
    else they make new, in their states (not LDH's NAD beside MDH1's, nor its N{-pS1}, nor
    `MAL{pS1}` for MDH1's `MAL`), or, neither making anything
    new, taking it away as they do, a second source; ``-1`` putting it back, a site turned back,
    the molecules they make taken back into those they take (PTEN's `PIP3 -> PIP2` beside `PIP2 ->
    PIP3`)."""
    out = set()
    for w, o in product(mine, last):
        undone = all(any(glue(w.takes[c], o.makes[e], m, n) is not None for c, m in w.gone)
                     for e, n in o.new) and all(any(
                         glue(w.makes[c], o.takes[d], m, n) is not None for c, m in w.new)
                                                for d, n in o.gone) and all(
            any(site == theirs and agree(was, after) and agree(now, before)
                for (_, _, site), (was, now) in w.changed.items())
            for (_, _, theirs), (before, after) in o.changed.items())
        alike = made_alike(w, o)
        if o.new and o.gone and undone:
            out.add(-1)
        if alike and any(
                glue(w.makes[c], o.makes[e], m, n) is not None
                for (c, m), (e, n) in product(w.new, o.new)) or not o.new and not w.new and any(
                glue(w.takes[c], o.takes[d], m, n) is not None
                for (c, m), (d, n) in product(w.gone, o.gone)):
            out.add(1)
        made = {was: now for now, was in o.kept.items()}
        for (c, m), (e, cp) in product(w.new, enumerate(o.makes)):
            for n in range(len(cp)):
                turned = {s: v for (f, k, s), v in o.changes.items() if (f, k) == (e, n)}
                have = w.makes[c][m][2]
                if alike and turned and glue(w.makes[c], cp, m, n) is not None and all(
                        agree(x := have.get(s, UNSTATED), after) and not agree(x, before)
                        for s, (before, after) in turned.items()):
                    out.add(1)
        for (c, m, site), (before, after) in w.changed.items():
            for (d, n, theirs), (start, end) in o.changed.items():
                if theirs != site or w.takes[c][m][0] != o.takes[d][n][0]:
                    continue
                if alike and agree(before, start) and agree(after, end) and glue(
                        w.takes[c], o.takes[d], m, n) is not None:
                    out.add(1)
                if undone and (d, n) in made and agree(before, end) and agree(
                        after, start) and glue(
                        w.takes[c], o.makes[made[d, n][0]], m, made[d, n][1]) is not None:
                    out.add(-1)
    return frozenset(out)


def _alone(stmt: Statement, policy: str, prefix: str) -> dict[str, str]:
    """The rules entry ``policy`` builds for ``stmt`` alone, as row ``prefix``, each by name to
    what it writes; none where it refuses it. Two rows' rules of one name and alike are one rule
    (the dissociation of `GRB2 binds EGFR{pY1068}` and of `GRB2 binds EGFR{pY1173}`)."""
    from .mechanisms import REGISTRY, _emit

    try:
        model, (emission,), *_ = _emit([(stmt, policy, prefix, None, None)], {}, REGISTRY)
    except MechanismError:
        return {}
    return {r: str(model.rules[r].rule_expression) for r in emission.rules}


def _chained(over: tuple[Statement, ...]) -> tuple[Statement, ...]:
    """``over`` read as a chain, in whatever order its rows but the last come. A row's subject
    (INDRA's active position: an enzyme, a controller) reads a molecule in the states the other
    rows but the last turn it to (MEK of RAF -> MEK -> ERK phosphorylated), as INDRA's
    ``MechLinker`` requires active forms; what a row takes is as it writes it (``F inhibits C``
    does nothing to ``C -> B``). Not from a row it drives (:func:`mechanisms._links`) but the last,
    unless that row is no nearer the last (:func:`mechanisms._far`: a loop feeds the way to the
    last row), nor a form another row degrades or binds to a partner the reader is free of; rows
    turning one state both ways give its modified or active form, two activities none. A row
    writing a molecule in a state it does not start in, or bound, reads what the rows making it so
    make, as far as they agree (FOXO in the nucleus as ``FOXO{-pT24}`` moved it there, RAF bound as
    ``RAS binds RAF{-pS259}`` took it), a row making it so turning it there or making it new, not
    carrying it (a move of ``M{pS1}``). Never a state the row writes or turns itself, nor a
    molecule it makes new (``X increases M``).
    A molecule made new that control rows only turn off is made active (``XIAP inhibits CASP3``)."""
    from .constraints import _subject
    from .mechanisms import (
        _CONTROL, _bound_both, _facets, _far, _links, _roles, _states, _turns,
    )
    from .statements import taken_and_made

    end, back = len(over) - 1, _roles(over)[0]
    links = {(i, j): set() if i in back else _links(over[i], over[j])
             for i in range(end) for j in range(end + 1) if i != j}
    far = _far(links, end)
    turns = [_turns(s) for s in over]
    made = [[(m.name, _states(m)) for m, e in given if e > 0 and (
        m.name in turns[i] or any(b.is_bound for b in m.bound_conditions)
        or all(t.name != m.name for t in taken))]
        for i, (taken, given) in enumerate(map(_bound_both, over))]
    drained = {(t.name, key, value) for s in over if not any(
        e > 0 for _, e in taken_and_made(s)[1]) for t in taken_and_made(s)[0]
        for key, value in _facets(t).items()}
    writes = []
    for j, row in enumerate(over):
        taken, given = taken_and_made(row)
        new = [m for m, e in given if e > 0 and all(t.name != m.name for t in taken)]
        subject = _subject(row)
        for agent in row.real_agent_list():
            name, stated = agent.name, _facets(agent)
            own = turns[j].get(name, {})
            if any(agent is m for m in new):  # active, where control rows only turn it off
                given = {(k, v) for i, s in enumerate(over) if isinstance(s, _CONTROL)
                         for k, v in turns[i].get(name, {}).items() if k not in stated}
                writes += [(agent, k, True) for k, v in given if v is False and (
                    k, True) not in given]
                continue
            others = [i for i in range(end) if i != j and (
                j == end or not links[(j, i)] or far[i] >= far[j])]
            values: dict[tuple, object] = {}
            for key, value in (_states(agent) if agent is subject else stated).items():
                if key[0] == "bond" and not value:
                    continue
                if forms := [f for i in others for n, f in made[i] if n == name
                             and f.get(key) == value and (n not in turns[i] or key[0] == "bond"
                                                          or turns[i][n].get(key) == value)]:
                    values |= {k: v for k, v in forms[0].items()
                               if k[0] != "bond" and all(f.get(k) == v for f in forms)}
            fed = set(values)
            # Bound away from a partner it is asked free of, as degraded (YAP1{pS127} held by
            # 14-3-3 is not the YAP1{~YWHAB} moving), itself or by the row that makes it so
            # (nor the YAP1 so moved into the nucleus).
            free = {b.agent.name for x in [agent, *(
                t for i in others for t in taken_and_made(over[i])[0] if t.name == name and any(
                    turns[i].get(name, {}).get(key) == value for key, value in stated.items()))]
                for b in x.bound_conditions if not b.is_bound}
            sequestered = {(t.name, key, value) for s in over if isinstance(s, Complex)
                           and free & {m.name for m in s.members} - {name}
                           for t in s.members if t.name == name
                           for key, value in _facets(t).items()}
            for i in others:
                control = isinstance(over[i], _CONTROL)
                if agent is not subject:
                    continue
                for key, value in turns[i].get(name, {}).items():
                    value = True if control else value
                    if key in fed or (name, key, value) in drained | sequestered:
                        continue
                    values[key] = True if True in (values.get(key), value) else (
                        value if values.get(key, value) == value else None)
            # One activity a molecule holds: `K{kinase:off}` is not K's `activity`.
            if agent.activity is not None or len({k for k in values if k[0] == "activity"}) > 1:
                values = {k: v for k, v in values.items() if k[0] != "activity"}
            writes += [(agent, key, value) for key, value in values.items()
                       if value is not None and key not in own and key not in stated]
    for agent, key, value in writes:
        _write(agent, key, value)
    return tuple(map(_written_out, over))


def _written_out(row: Statement) -> Statement:
    """``row``, written out on each side of a conversion what only the other writes of a molecule:
    a state it takes it in stays, one it makes it in it takes in the other value, a bond it makes
    it takes unmade; the partner in that bond alike (as :func:`_complete` completes its rule)."""
    from .mechanisms import _facets

    if not isinstance(row, Conversion):
        return row
    left = list(row.obj_from)
    partners = [(b.agent, [m]) for m in row.obj_to for b in m.bound_conditions if b.is_bound]
    for m, to in [*((m, [b.agent for b in m.bound_conditions if b.is_bound])
                    for m in row.obj_to), *partners]:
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


def _complete(model: pysb.Model) -> None:
    """Pair each product molecule with the reactant molecule it carries over (BioNetGen pairs them
    by type, in order, where both state the same sites, and refuses a molecule made new short of a
    site): a reactant leaving out a state the product writes takes it in another (``A becomes
    A{pS1}`` takes ``A{-pS1}``), and a product leaving out a site the reactant states is written in
    full, unstated sites as it starts (``A{pS1} becomes A``)."""
    from .mechanisms import default_state

    for rule in model.rules:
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


def _whole(model: pysb.Model) -> None:
    """A molecule a rule takes away takes what it is bound to with it, as BioNetGen deletes the
    whole species: each bond to any partner of it written as the partner the rules bond that site
    to, where they bond it to one alone (`K{!X} is degraded` takes K:X)."""

    bonds = partners(model)
    for rule in (r for r in model.rules if not r.delete_molecules):
        left = Counter(mp.monomer.name for cp in rule.product_pattern.complex_patterns
                       if cp is not None for mp in cp.monomer_patterns)
        sides = []
        for cp in rule.reactant_pattern.complex_patterns:
            if cp is None:
                sides.append(cp)
                continue
            mps, numbers = list(cp.monomer_patterns), count(100)
            for i, mp in enumerate(list(mps)):
                if left[mp.monomer.name] > 0:
                    left[mp.monomer.name] -= 1
                    continue
                for site, value in mp.site_conditions.items():
                    state, bond = _split(value)
                    if bond is not pysb.ANY or len(ends := bonds.get((mp.monomer.name, site),
                                                                     set())) != 1:
                        continue
                    (name, theirs), n = next(iter(ends)), next(numbers)
                    mps[i] = mps[i].monomer(**(mps[i].site_conditions | {
                        site: n if state is None else (state, n)}))
                    mps.append(model.monomers[name](**{theirs: n}))
            sides.append(pysb.ComplexPattern(mps, cp.compartment))
        rule.reactant_pattern = pysb.ReactionPattern(sides)


