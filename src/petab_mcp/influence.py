"""The signs a joint binding's rows (:data:`statements.JOIN`) can drive the row joined last with,
read off the rows themselves rather than rules about statement types.

Each row is built alone by mass action (the library's own entry where it has one, else INDRA's
default, else a basal step), and BioNetGen expands the rows into reactions. As in Kappa's influence
map, the graph runs from each reaction to each pattern a rule takes, up where the reaction leaves
more molecules matching it and down where fewer (binding a catalyst into a form its rule takes
alike moves nothing), and from each pattern to the rule's reactions (up: mass action). A row drives
the last where a path leads from one of its reactions to one of the last row's, or to what that row
makes, whichever it meets first; each path signs it by the product of its edges. One path of a
sign is enough to support that sign, as INDRA's model checker holds a statement supported by one
path: a phosphatase beside its kinase supports both, draining one form and feeding the other."""

import json
from collections import Counter
from copy import deepcopy
from itertools import count

import pysb
from indra.assemblers.pysb.assembler import _n
from indra.statements import ActivityCondition, Complex, Conversion, ModCondition, Statement
from pysb.bng import generate_equations
from pysb.pattern import match_complex_pattern

from .errors import MechanismError
from .statements import JOIN

#: Steps walked per row before it is taken to have shown every sign it can.
_STEPS = 200_000

_known: dict[tuple, tuple] = {}


def signs(over: tuple[Statement, ...], rows: list[str]) -> tuple[frozenset[int], ...]:
    """For each of ``over``'s rows, prefixed ``rows``, the signs of the paths from its reactions
    to the last row's reactions or what they make; empty where none leads there. The last row
    drives itself up."""
    return _signed(over, rows)[0]


def member_signs(over: tuple[Statement, ...], rows: list[str]) -> dict[tuple[int, str], frozenset]:
    """:func:`signs` of each member of a binding row, ``(row, name)``, from the reactions binding
    it alone."""
    return _signed(over, rows)[1]


def _signed(over: tuple[Statement, ...], rows: list[str]) -> tuple:
    key = tuple(json.dumps({k: v for k, v in s.to_json().items() if k not in ("id", "evidence")},
                           sort_keys=True) for s in over)
    if key not in _known:
        if len(_known) > 256:
            _known.clear()
        _known[key] = _signs(over, rows)
    return _known[key]


def _signs(over: tuple[Statement, ...], rows: list[str]) -> tuple:
    from .mechanisms import BASAL, INDRA_DEFAULT, MASS_ACTION, REGISTRY, _state_unwritten, assemble
    from .regulation import _claim, _runs
    from .statements import name_key

    binding = JOIN.join(rows)
    over = _chained(tuple(deepcopy(stmt) for stmt in over))  # rows may share an agent
    keys = [name_key(_state_unwritten(s)) for s in over]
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
    model, emissions = assemble(built)
    _complete(model)
    _seed(model)
    _expand(model, binding)
    row_of = {rule: i for i, e in enumerate(emissions) for rule in e.rules}
    claims = [_claim(model, stmt) for stmt in over]
    # Each pattern a rule takes, one node however many rules take it: a path making a form and
    # spending it again (a kinase feeding its phosphatase) passes it twice.
    takes: dict[tuple, set[str]] = {}
    patterns: dict[str, pysb.ComplexPattern] = {}
    for rule in model.rules:
        for back, side in ((False, rule.reactant_pattern), (True, rule.product_pattern)):
            for cp in side.complex_patterns if not back or rule.is_reversible else ():
                if cp is not None:
                    patterns.setdefault(key := repr(_matchable(cp)), _matchable(cp))
                    takes.setdefault((rule.name, back), set()).add(key)
    end = len(over) - 1
    last = next(r for r in model.rules if row_of.get(r.name) == end)
    # What the last row makes: its forward products, unless it takes them as they are.
    made = {repr(_matchable(cp)) for cp in last.product_pattern.complex_patterns
            if cp is not None and repr(cp) not in map(repr, last.reactant_pattern.complex_patterns)}
    patterns |= {key: _matchable(cp) for cp in last.product_pattern.complex_patterns
                 if cp is not None and (key := repr(_matchable(cp))) in made}
    known: dict[tuple[str, int], int] = {}

    def matches(key: str):
        def of(species: int) -> int:  # how often: a dimer holds two of its monomer's form
            if (key, species) not in known:
                known[key, species] = match_complex_pattern(
                    patterns[key], model.species[species], count=True)
            return known[key, species]
        return of

    def bonds(species: list[int], name: str | None = None) -> int:
        """The bonds of ``species``' molecules (named ``name``), each end once."""
        return sum(isinstance(_split(value)[1], int) for i in species
                   for mp in model.species[i].monomer_patterns
                   if name is None or mp.monomer.name == name
                   for value in mp.site_conditions.values())

    edges: dict[object, list[tuple[object, int]]] = {}
    by_row: dict[int, list[int]] = {}
    # The rows each reaction is of: a path passes a row once, as a rule of Kappa's map; a binding,
    # then a larger complex of it coming apart, or one form of a catalyst spending what another
    # form of it takes, reads one row as two.
    of: dict[int, frozenset] = {}
    changed: dict[tuple, frozenset] = {}  # by reaction and pattern, the species of it changed
    for k, rx in enumerate(model.reactions):
        of[k] = frozenset(("row", row_of[r]) for r in rx["rule"] if r in row_of)
        # A row drives by its own way forward; its way back carries another row's paths.
        for i in {row_of[r] for r in rx["rule"] if r in row_of}:
            # A binding's way back is any complex coming apart, its own or a larger one.
            if _runs(rx, claims[i]) >= 0 and not (isinstance(over[i], Complex) and bonds(
                    rx["products"]) < bonds(rx["reactants"])):
                by_row.setdefault(i, []).append(k)
        for taken in set().union(*(takes.get(w, set()) for w in zip(rx["rule"], rx["reverse"]))):
            edges.setdefault(taken, []).append((k, 1))
        spent = list((Counter(rx["reactants"]) - Counter(rx["products"])).elements())
        delta = Counter(rx["products"])
        delta.subtract(rx["reactants"])
        for key in patterns:
            net = sum(map(matches(key), rx["products"])) - sum(map(matches(key), rx["reactants"]))
            if net:
                # The patterns whose molecules it spends lowering this one: reached through one of
                # them, it takes back what the path made, where the path raised this one too.
                via = frozenset() if net > 0 else frozenset(
                    other for other in patterns
                    if any(matches(key)(i) and matches(other)(i) for i in spent))
                edges.setdefault(k, []).append((key, 1 if net > 0 else -1, via))
                changed[k, key] = frozenset(i for i, n in delta.items() if n and matches(key)(i))
    targets = set(by_row.get(end, [])) | made
    # A path steps on from a pattern only into a reaction taking a species the one before changed:
    # T making unphosphorylated M drives no degradation of phosphorylated M.
    steps = (changed, {k: frozenset(rx["reactants"]) for k, rx in enumerate(model.reactions)})
    # What each row raises by its own way forward.
    ups = {("row", i): {key for k in ks for key, edge, _ in edges.get(k, []) if edge > 0}
           for i, ks in by_row.items()}
    raises = {k: frozenset().union(*(ups.get(row, ()) for row in rows)) for k, rows in of.items()}
    edges = {node: [(nxt, edge, of.get(nxt, frozenset()) if isinstance(nxt, int) else frozenset(),
                     via[0] if via else frozenset()) for nxt, edge, *via in out]
             for node, out in edges.items()}
    rows_found = tuple(frozenset({1}) if i == end
                       else _found(edges, by_row.get(i, []), i, targets, raises, steps)
                       for i in range(len(over)))
    # A binding's members each by the reactions binding it: Y of `X binds K binds Y` drives what
    # takes K free of X no way.
    members = {(i, member.name): _found(
        edges, [k for k in by_row.get(i, []) if bonds(model.reactions[k]["products"], name)
                > bonds(model.reactions[k]["reactants"], name)], i, targets, raises, steps)
        for i, stmt in enumerate(over[:-1]) if isinstance(stmt, Complex)
        for member in stmt.members if (name := _n(member.name)) in model.monomers.keys()}
    return rows_found, members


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
    (INDRA's active position: an enzyme, a controller), and what the last row takes, read a
    molecule in the states the other rows but the last turn it to (MEK of RAF -> MEK -> ERK
    phosphorylated; T185's phosphorylation under Y187's); any row a control row's object in the
    activity it turns, as INDRA's ``MechLinker`` requires active forms. Not from a row it drives
    (:func:`mechanisms._links`) but the last, unless that row is farther from the last
    (:func:`mechanisms._far`: a loop feeds the way to the last row), nor a form another row
    degrades or binds to a partner the reader is free of; rows turning one state both ways give its modified or active form, two activities
    none. A row writing a molecule in a state it
    does not start in reads what the rows making it so make, as far as they agree (FOXO in the
    nucleus as ``FOXO{-pT24}`` moved it there), a row making it so turning it there or making it
    new, not carrying it (a move of ``M{pS1}``). Never a state the row writes or turns itself, a
    molecule it makes new (``X increases M``), nor a row turning the molecule itself but the last."""
    from .constraints import _subject
    from .mechanisms import _CONTROL, _facets, _far, _links, _start_locations, _turns
    from .statements import taken_and_made

    end, starts = len(over) - 1, _start_locations(over)
    links = {(i, j): _links(over[i], over[j], starts) for i in range(end) for j in range(end + 1)
             if i != j}
    far = _far(links, end)
    turns = [_turns(s) for s in over]
    made = [[(m.name, _facets(m)) for m, e in given if e > 0 and (
        m.name in turns[i] or all(t.name != m.name for t in taken))]
        for i, (taken, given) in enumerate(map(taken_and_made, over))]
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
            if any(agent is m for m in new) or j != end and own:
                continue
            others = [i for i in range(end) if i != j and (
                j == end or not links[(j, i)] or far[i] > far[j])]
            values: dict[tuple, object] = {}
            for key, value in stated.items():
                if value is False or key == ("location",) and value == starts.get(name):
                    continue  # the state it starts in, made by no row alone
                if forms := [f for i in others for n, f in made[i] if n == name
                             and f.get(key) == value and (n not in turns[i] or turns[i][n].get(
                                 key) == value)]:
                    values |= {k: v for k, v in forms[0].items() if all(f.get(k) == v for f in forms)}
            fed = set(values)
            # Bound away from a partner it is asked free of, as degraded (YAP1{pS127} held by
            # 14-3-3 is not the YAP1{~YWHAB} moving).
            free = {b.agent.name for b in agent.bound_conditions if not b.is_bound}
            sequestered = {(t.name, key, value) for s in over if isinstance(s, Complex)
                           and free & {m.name for m in s.members} - {name}
                           for t in s.members if t.name == name
                           for key, value in _facets(t).items()}
            for i in others:
                control = isinstance(over[i], _CONTROL)
                if not (control or j == end or agent is subject):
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
    return over


def _write(agent, key: tuple, value) -> None:
    """Write state ``key`` (:func:`mechanisms._facets`) on ``agent`` as ``value``."""
    if key[0] == "mod":
        agent.mods.append(ModCondition(*key[1:], value))
    elif key[0] == "activity":
        agent.activity = ActivityCondition(key[1], value)
    elif key[0] == "location":
        agent.location = value


def _found(edges: dict, starts: list, row: int, targets: set,
           raises: dict | None = None, steps: tuple[dict, dict] | None = None) -> frozenset[int]:
    """The signs of the simple paths from one of ``starts`` (row ``row``'s reactions forward) to
    ``targets``, through no other reaction of a row they passed (each edge's rows), nor down out of
    a reaction onto a pattern a row of the path ``raises``, spending molecules of the pattern it
    was reached through (each edge's ``via``: a kinase's product its phosphatase takes back), nor
    from a pattern into a reaction taking none of its species the reaction before changed
    (``steps``: by reaction and pattern, the species changed; by reaction, those taken), the
    shorter first: walked depth first to a depth that grows until no path is cut short (a ring of
    bindings holds more paths than any budget walks)."""
    raises = raises or {}
    changed, taken = steps or ({}, {})
    found: set[int] = set()
    budget = _STEPS
    depth, cut = 2, True
    while cut and budget and len(found) < 2:
        cut = False
        stack = [(start, 1, frozenset({("row", row)}), 0, None, frozenset()) for start in starts]
        while stack and budget and len(found) < 2:
            node, sign, seen, steps, came, raised = stack.pop()
            budget -= 1
            if node in targets:
                found.add(sign)
            elif steps == depth:
                cut = cut or bool(edges.get(node))
            else:
                for nxt, edge, rows, via in edges.get(node, []):
                    if nxt not in seen and rows.isdisjoint(seen) and not (
                            came in via and nxt in raised) and not (
                            (came, node) in changed and not changed[came, node] & taken[nxt]):
                        stack.append((nxt, sign * edge, seen | {nxt, *rows}, steps + 1, node,
                                      raised | raises.get(node, frozenset())))
        depth += 2
    return frozenset(found)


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


def _expand(model: pysb.Model, binding: str) -> None:
    """Expand ``model`` into reactions, a complex holding one of each molecule, two of one that
    binds its own kind or binds such a one (a dimer of liganded receptors): INDRA's default binds a
    complex of three pairwise, which polymerises without end, and of four into every graph of its
    bonds. A rule nothing it takes is formed for (two kinases phosphorylating each other) is given
    what it takes, as the rows outside the chain or a seed would, until each rule fires."""
    pairs = {m.name for m in model.monomers if m.name.lower() in m.sites}
    caps = _Caps({m.name: 1 + (m.name in pairs or any(p.lower() in m.sites for p in pairs))
                  for m in model.monomers})
    agg = max(2, sum(caps.values()))
    seeded = [ic.pattern for ic in model.initials]
    while True:
        try:
            generate_equations(model, max_agg=agg, max_stoich=caps)
        except Exception as exc:  # BioNetGen fails as a bare Exception
            if "no reactions were found" not in str(exc):
                said = next((line.strip() for line in str(exc).splitlines()
                             if "ERROR" in line), str(exc).strip().splitlines()[-1])
                raise MechanismError(
                    f"binding {binding!r}: BioNetGen cannot expand its rows, each built alone as "
                    f"mass action does, so no path through them can be traced ({said}): write "
                    "each molecule a row changes in the states it finds and leaves it in, or bind "
                    "the rows apart"
                ) from None
        fired = {name for rx in model.reactions for name in rx["rule"]}
        grown = False
        for cp in (cp for rule in model.rules if rule.name not in fired
                   for cp in rule.reactant_pattern.complex_patterns if cp is not None):
            species = _concrete(model, cp, set())
            if species is None or any(species.is_equivalent_to(s) for s in seeded):
                continue
            if not grown:
                model.reset_equations()
            grown = True
            seeded.append(species)
            amount = pysb.Parameter(f"seed_{len(seeded)}", 1.0, _export=False)
            model.add_component(amount)
            model.add_initial(pysb.Initial(species, amount, _export=False))
        if not grown:
            return


class _Caps(dict):
    """Each monomer's most molecules in one complex, as BioNetGen's ``max_stoich`` reads it."""

    def __str__(self) -> str:
        return "{" + ",".join(f"{name}=>{n}" for name, n in self.items()) + "}"


def _matchable(cp: pysb.ComplexPattern) -> pysb.ComplexPattern:
    """``cp`` as pysb's matcher reads it, which matches neither as written: a site's state over
    any bond (``('p', WILD)``) as the state alone, and a bond to any partner (Transphosphorylation's
    dimer) joining the molecule of ``cp`` INDRA names the site after, by number."""
    monomers = [mp.monomer for mp in cp.monomer_patterns]
    conditions = [{site: value[0] if isinstance(value, tuple) and value[1] is pysb.WILD else value
                   for site, value in mp.site_conditions.items()} for mp in cp.monomer_patterns]
    numbers = count(100)
    for i, condition in enumerate(conditions):
        for site, value in list(condition.items()):
            if len(monomers) > 1 and _split(value)[1] is pysb.ANY and (
                    j := _named(monomers, conditions, i, site)) is not None:
                _bind(condition, site, bond := next(numbers))
                _bind(conditions[j], monomers[i].name.lower(), bond)
    return pysb.ComplexPattern([m(**c) for m, c in zip(monomers, conditions)], cp.compartment,
                               match_once=cp.match_once)


def _named(monomers: list, states: list[dict], i: int, site: str) -> int | None:
    """The molecule of ``monomers`` other than ``i`` that INDRA names ``site`` of ``i`` after, its
    own site for ``i`` unbound in ``states``."""
    back = monomers[i].name.lower()
    return next((j for j, m in enumerate(monomers) if j != i and m.name.lower() == site
                 and back in m.sites and _split(states[j].get(back))[1] is None), None)


def _bind(state: dict, site: str, bond: int) -> None:
    """Bond ``site`` of ``state`` as ``bond``, its state kept."""
    written = _split(state.get(site))[0]
    state[site] = bond if written is None else (written, bond)


def _seed(model: pysb.Model) -> None:
    """One molecule of each monomer in its start state, and of each form or complex a rule takes
    that writes a state or bond no rule makes (:func:`_concrete`): what the rows act on is there to
    act on, and what they make they make."""
    from .mechanisms import default_state

    made = {x for rule in model.rules
            for x in _written(rule.product_pattern) - _written(rule.reactant_pattern)}
    forms = [pysb.ComplexPattern([m(**default_state(m))], None) for m in model.monomers]
    for rule in model.rules:
        for cp in rule.reactant_pattern.complex_patterns:
            if cp is not None and (species := _concrete(model, cp, made)) is not None \
                    and not any(species.is_equivalent_to(f) for f in forms):
                forms.append(species)
    for n, species in enumerate(forms):
        amount = pysb.Parameter(f"seed_{n}", 1.0, _export=False)
        model.add_component(amount)
        model.add_initial(pysb.Initial(species, amount, _export=False))


def _written(side: pysb.ReactionPattern) -> set[tuple]:
    """``(monomer, site, state)`` for each state ``side`` writes, ``(monomer, site, "bond")`` for
    each bond."""
    out = set()
    for cp in side.complex_patterns:
        for mp in cp.monomer_patterns if cp is not None else ():
            for site, value in mp.site_conditions.items():
                state, bond = _split(value)
                if isinstance(state, str):
                    out.add((mp.monomer.name, site, state))
                if isinstance(bond, int):
                    out.add((mp.monomer.name, site, "bond"))
    return out


def _split(value) -> tuple:
    """A site condition as ``(state, bond)``, either ``None``."""
    if isinstance(value, tuple):
        return value
    return (value, None) if isinstance(value, str) else (None, value)


def _concrete(model: pysb.Model, cp: pysb.ComplexPattern, made: set[tuple]
              ) -> pysb.ComplexPattern | None:
    """``cp`` as one species, writing the states and bonds no rule makes (``made``), the rest as it
    starts. A bond to any partner joins the molecule of ``cp`` INDRA names the site after, or, for
    a lone molecule, a new one in its start state (``EGFR{!EGFR}`` a dimer, ``RAF{!KSR, !RAS}``). ``None`` where it
    writes nothing no rule makes, or is no one complex so written."""
    from .mechanisms import default_state

    mps = list(cp.monomer_patterns)
    lone = len(mps) == 1
    states = [default_state(mp.monomer) for mp in mps]
    new, loose, numbers = False, [], count(100)
    for i, mp in enumerate(mps):
        name = mp.monomer.name
        for site, value in mp.site_conditions.items():
            state, bond = _split(value)
            if isinstance(state, str) and state in mp.monomer.site_states.get(site, ()) \
                    and (name, site, state) not in made:
                states[i][site], new = state, True
            if bond is None or bond is pysb.WILD or (name, site, "bond") in made:
                continue
            new = True
            if isinstance(bond, int):
                _bind(states[i], site, bond)
            else:
                loose.append((i, site))
    for i, site in loose:
        back = mps[i].monomer.name.lower()
        if (j := _named([mp.monomer for mp in mps], states, i, site)) is not None:
            _bind(states[i], site, bond := next(numbers))
            _bind(states[j], back, bond)
        elif lone:
            partner = next((m for m in model.monomers if m.name.lower() == site
                            and back in m.sites), None)
            if partner is None:
                continue
            mps.append(pysb.MonomerPattern(partner, {}, None))
            states.append(default_state(partner))
            _bind(states[0], site, bond := next(numbers))
            _bind(states[-1], back, bond)
        else:
            return None
    if not new:
        return None
    species = pysb.ComplexPattern([mp.monomer(**state) for mp, state in zip(mps, states)], None)
    return species if species.is_concrete() and _joined(states) else None


def _joined(states: list[dict]) -> bool:
    """Whether the molecules of ``states`` are one complex, joined by their bonds."""
    reach, bonds = {0}, [{_split(v)[1] for v in state.values()} - {None} for state in states]
    while grown := {j for j, b in enumerate(bonds) if j not in reach
                    and any(b & bonds[i] for i in reach)}:
        reach |= grown
    return len(reach) == len(states)
