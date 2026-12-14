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

from copy import deepcopy
from itertools import count

import pysb
from indra.statements import ActivityCondition, ModCondition, Statement
from pysb.bng import generate_equations
from pysb.pattern import match_complex_pattern

#: Steps walked per row before it is taken to have shown every sign it can.
_STEPS = 200_000

_known: dict[tuple, tuple[frozenset[int], ...]] = {}


def signs(over: tuple[Statement, ...]) -> tuple[frozenset[int], ...]:
    """For each of ``over``'s rows, the signs of the paths from its reactions to the last row's
    reactions or what they make; empty where none leads there. The last row drives itself up."""
    key = tuple((type(s).__name__, s.matches_key()) for s in over)
    if key not in _known:
        if len(_known) > 256:
            _known.clear()
        _known[key] = _signs(over)
    return _known[key]


def _signs(over: tuple[Statement, ...]) -> tuple[frozenset[int], ...]:
    from .mechanisms import BASAL, INDRA_DEFAULT, MASS_ACTION, REGISTRY, _rules_alone, assemble
    from .regulation import _claim, _runs

    over = _chained(tuple(deepcopy(stmt) for stmt in over))  # rows may share an agent
    rows = [(s, next((p for p in (MASS_ACTION, INDRA_DEFAULT, BASAL) if (type(s).__name__, p)
                      in REGISTRY and _rules_alone(s, p, REGISTRY)), INDRA_DEFAULT), f"row{i}")
            for i, s in enumerate(over)]
    model, emissions = assemble(rows)
    _complete(model)
    _seed(model)
    # Complexes as large as one of each molecule: INDRA's default binds a complex of three
    # pairwise, which polymerises without end, and no path needs a molecule twice over.
    try:
        generate_equations(model, max_agg=max(2, len(model.monomers)))
    except Exception as exc:  # BioNetGen fails as a bare Exception
        if "no reactions were found" not in str(exc):
            raise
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
    known: dict[tuple[str, int], bool] = {}

    def matches(key: str):
        def of(species: int) -> bool:
            if (key, species) not in known:
                known[key, species] = match_complex_pattern(patterns[key], model.species[species])
            return known[key, species]
        return of

    edges: dict[object, list[tuple[object, int]]] = {}
    by_row: dict[int, list[int]] = {}
    of_row: dict[int, set[int]] = {}
    for k, rx in enumerate(model.reactions):
        # A row drives by its own way forward; its way back (a complex coming apart) carries
        # another row's paths, not its own.
        for i in {row_of[r] for r in rx["rule"] if r in row_of}:
            of_row.setdefault(i, set()).add(k)
            if _runs(rx, claims[i]) >= 0:
                by_row.setdefault(i, []).append(k)
        for taken in set().union(*(takes.get(w, set()) for w in zip(rx["rule"], rx["reverse"]))):
            edges.setdefault(taken, []).append((k, 1))
        for key in patterns:
            net = sum(map(matches(key), rx["products"])) - sum(map(matches(key), rx["reactants"]))
            if net:
                edges.setdefault(k, []).append((key, 1 if net > 0 else -1))
    targets = set(by_row.get(end, [])) | made
    sides = {(tuple(sorted(rx["reactants"])), tuple(sorted(rx["products"]))): k
             for k, rx in enumerate(model.reactions)}
    back = {sides[key]: sides[key[::-1]] for key in sides if key[::-1] in sides}
    return tuple(frozenset({1}) if i == end else _found(edges, back, by_row.get(i, []),
                                                        of_row.get(i, set()), targets)
                 for i in range(len(over)))


def _chained(over: tuple[Statement, ...]) -> tuple[Statement, ...]:
    """``over`` read as a chain: each later row acting on a molecule an earlier row turns acts on
    it as turned, as a composed or folded step reads it (MEK of RAF -> MEK -> ERK phosphorylated),
    and a control row's object in the activity it turns, as INDRA's ``MechLinker`` requires active
    forms. Not a state the later row writes, or turns itself (EGF activating the EGFR cetuximab
    inhibits, a phosphatase after its kinase)."""
    from .mechanisms import _CONTROL, _facets, _turns

    for i, stmt in enumerate(over):
        control = isinstance(stmt, _CONTROL)
        for name, turned in _turns(stmt).items():
            for later in over[i + 1:]:
                own = _turns(later).get(name, {})
                for agent in later.real_agent_list():
                    if agent.name != name:
                        continue
                    for key, value in turned.items():
                        if key not in own and key not in _facets(agent):
                            _write(agent, key, True if control else value)
    return over


def _write(agent, key: tuple, value) -> None:
    """Write state ``key`` (:func:`mechanisms._facets`) on ``agent`` as ``value``."""
    if key[0] == "mod":
        agent.mods.append(ModCondition(*key[1:], value))
    elif key[0] == "activity":
        agent.activity = ActivityCondition(key[1], value)
    elif key[0] == "location":
        agent.location = value


def _found(edges: dict, back: dict, starts: list, own: set, targets: set) -> frozenset[int]:
    """The signs of the simple paths from one of ``starts`` (one row's reactions forward) to
    ``targets``, through none of ``own`` (all of that row's), nor a reaction and its way back
    (``back``), walked depth first."""
    found: set[int] = set()
    budget = _STEPS
    own = frozenset(own)
    stack = [(start, 1, own | {back.get(start)}) for start in starts]
    while stack and budget and len(found) < 2:
        node, sign, seen = stack.pop()
        budget -= 1
        if node in targets:
            found.add(sign)
            continue
        for nxt, edge in edges.get(node, []):
            if nxt not in seen:
                stack.append((nxt, sign * edge, seen | {nxt, back.get(nxt)}))
    return frozenset(found)


def _complete(model: pysb.Model) -> None:
    """Write in full, unstated sites as it starts, each product molecule leaving out a site the
    reactant molecule it carries over states (``A{pS1} becomes A``; BioNetGen pairs them by type,
    in order): BioNetGen makes it new, and refuses a new molecule short of a site."""
    from .mechanisms import default_state

    for rule in model.rules:
        before: dict[str, list[set[str]]] = {}
        for cp in rule.reactant_pattern.complex_patterns:
            for mp in cp.monomer_patterns if cp is not None else ():
                before.setdefault(mp.monomer.name, []).append(set(mp.site_conditions))
        seen: dict[str, int] = {}

        def full(mp: pysb.MonomerPattern) -> pysb.MonomerPattern:
            n = seen[mp.monomer.name] = seen.get(mp.monomer.name, -1) + 1
            sites = before.get(mp.monomer.name, [])
            if n >= len(sites) or not sites[n] - set(mp.site_conditions):
                return mp
            return mp.monomer(**(default_state(mp.monomer) | mp.site_conditions))

        rule.product_pattern = pysb.ReactionPattern([
            None if cp is None else pysb.ComplexPattern(
                [full(mp) for mp in cp.monomer_patterns], cp.compartment)
            for cp in rule.product_pattern.complex_patterns])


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
    a lone molecule, a new one in its start state (``EGFR{!EGFR}`` a dimer). ``None`` where it
    writes nothing no rule makes, or is no one complex so written."""
    from .mechanisms import default_state

    mps = list(cp.monomer_patterns)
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
        elif len(mps) == 1:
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
