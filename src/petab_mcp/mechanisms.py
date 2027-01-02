"""The mechanism library and the assembler that applies it.

A mechanism is a policy: it receives one statement and the model under construction, and emits
the PySB rules and parameters that statement implies. That is the shape of
INDRA's own PySB assembler policies, so this module extends a dispatch that already exists —
INDRA supplies monomer and site construction, we supply the transformations.

Entries are keyed ``(statement class name, policy)``, and the two halves are deliberately
separate. ``Phosphorylation`` with INDRA's mass action and with an agent-written
Michaelis-Menten are two entries making the same biological claim through different mathematics;
collapsing them would leave the library unable to express "the same mechanism, simplified",
which is an axis model revision often moves along.

Why a policy RETURNS what it emitted rather than leaving it to be found: the PEtab parameter
table must list every estimated parameter, and that list is currently recovered by scanning the
model for symbols with no row yet (:mod:`reconcile`). A generated model needs no scanning — the
generator knows what it generated. :class:`Emission` is that record, and it doubles as the
per-instantiation binding that makes a cross-instance ``revise`` addressable at all.

Policies must emit CONCRETE rules. An unbound site pattern is where rule-based models blow up
under ``generate_equations``, and larger models are where that would surface.

Assembly is two passes because a PySB monomer is declared once with ALL its sites, before any
rule names one: :func:`assemble` first runs INDRA's own monomer pass over every row, then the
policies. A policy therefore never creates a monomer, only patterns over existing ones.

The library is not closed. When no entry expresses what the agent needs it WRITES one
(:func:`written`), and that entry joins the run's library for every later call. A missing entry
is therefore a prompt to write one, not a dead end, and :class:`MechanismError` still records it
so the entries agents had to invent can be counted and promoted into this module.
"""

from __future__ import annotations

import keyword
import math
import re
from collections.abc import Callable, Iterable, Iterator
from collections import Counter
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from itertools import count, permutations

import pysb
import sympy
from indra.assemblers.pysb import assembler as _indra_assembler
from indra.assemblers.pysb.assembler import Policy as IndraPolicy
from indra.assemblers.pysb.assembler import (
    PysbAssembler,
    UnknownPolicyError,
    get_annotation,
    get_monomer_pattern,
    statement_whitelist,
)
from indra.assemblers.pysb.base_agents import BaseAgentSet
from indra.assemblers.pysb.sites import get_mod_site_name, states
from indra.statements import (
    ActivityCondition,
    AddModification,
    Agent,
    Autophosphorylation,
    BoundCondition,
    Complex,
    Conversion,
    DecreaseAmount,
    Gap,
    Gef,
    IncreaseAmount,
    ModCondition,
    Modification,
    MutCondition,
    NotAStatementName,
    RegulateActivity,
    RemoveModification,
    Statement,
    Translocation,
    Transphosphorylation,
    get_all_descendants,
    modclass_to_modtype,
    stmts_from_json,
)
from indra.assemblers.pysb.assembler import _n, get_site_pattern
from indra.assemblers.pysb.sites import get_binding_site_name
from pysb import ANY
from pysb.core import (
    ComponentDuplicateNameError,
    DanglingBondError,
    ReactionPattern,
    RuleExpression,
    as_complex_pattern,
    time,
)
from pysb.pattern import match_complex_pattern

from .errors import MechanismError
from .influence import (
    Effect,
    Network,
    Reactions,
    alone,
    complete,
    network,
    reactions,
)
from .regulation import RECORDED
from .schemes import Joint, joint_scheme, joint_sides
from .statements import (
    JOIN,
    REGULATOR_NAME,
    Composed,
    PopulationTransition,
    name_key,
    named_agents,
    with_defaults,
)
from .statements import roles as statement_roles


@dataclass(frozen=True)
class Binding:
    """What is built once: the statements ``over`` of the rows its ``key`` names, one or several
    (``r1+r2``, :data:`statements.JOIN`) in its order, under one policy, its ``parameters`` as they
    are bound (:func:`bind`)."""

    key: str
    over: tuple[Statement, ...]
    policy: str
    parameters: dict | None = None

    @property
    def claim(self) -> Statement | tuple[Statement, ...]:
        """What its entry is of: its row's statement, or its rows'."""
        return self.over if len(self.over) > 1 else self.over[0]


def bindings(statements: dict[str, dict], given: dict[str, dict]) -> list[Binding]:
    """The bindings ``given``, each its ``policy`` and ``parameters`` by its key, each over its own
    of the ``statements``, INDRA's JSON by row (:func:`operations.bound_rows`)."""
    return [Binding(key, tuple(stmts_from_json([
        with_defaults(statements[p]) for p in key.split(JOIN)])), b["policy"], b.get("parameters"))
        for key, b in given.items()]


@dataclass(frozen=True)
class Emission:
    """What one binding's instantiation added."""

    entry: tuple[str, str]
    #: The binding's key (:class:`Binding`), which its rules and parameters are named by.
    prefix: str
    rules: tuple[str, ...]
    parameters: tuple[str, ...]
    #: Its parameter binding (:func:`bind`): kind -> the shared id or the number that replaced
    #: ``<prefix>_<kind>``.
    bound: dict[str, str | float] = field(default_factory=dict)
    #: The sites the row's scheme (:mod:`schemes`) gave molecules that had none such, and no
    #: earlier row's scheme had: molecule -> site -> its states (none for a binding site).
    sites_added: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    #: The amounts the row's scheme rates read besides its regulators: each one's observable ->
    #: the amount as the rate writes it (``ERK{pY187}``, ``sub(T202='p')``), which the model must
    #: form (:func:`problem_sbml.to_antimony`).
    amounts: dict[str, str] = field(default_factory=dict)
    #: The regulators its chain implies (:attr:`implied`) whose kind its net rate records
    #: otherwise (:func:`regulation.record`), by the kind implied and position:
    #: ``modulated_by_0`` -> ``inhibited_by``, ``inhibited_by_1`` -> ``modulated_by``.
    derived: dict[str, str] = field(default_factory=dict)
    #: What the regulators are signed on, kept to sign them again on another version's bounds:
    #: its net rate and the amounts each regulator reads (:func:`regulation.stored`), or
    #: why it has none.
    rate: dict = field(default_factory=dict)
    #: Of a joint binding, the drivers of its reaction its rate reads (:func:`_coarse_grained`), by
    #: kind, each agent's JSON: signed and traced.
    implied: dict[str, list[dict]] = field(default_factory=dict)
    #: Every agent driving its reaction, read or not, each ``{"agent", "rows", "sign", "instead"}``:
    #: the rows it drives it by, their sign, None where their paths support both, and what else the
    #: rate could read for it to do the other way, if anything.
    drivers: tuple[dict, ...] = ()
    #: Whether its chain makes too many forms to follow (:attr:`influence.Network.large`): its
    #: drivers unsigned, no row refused for want of a path.
    unfollowed: bool = False
    #: The inputs whose sign takes too many terms to work out.
    unsolved: tuple[str, ...] = ()
    #: The rows whose reactions its reaction adds up (:meth:`influence.Reactions.add_up`), in the
    #: binding's order.
    steps: tuple[str, ...] = ()
    #: The reaction its scheme writes, the sum of its steps': what its net rate is the rate of
    #: (:func:`regulation.net_rate`), :meth:`statements.Composed.to_json`.
    reaction: dict = field(default_factory=dict)
    #: The molecules only its rows make, by name (:func:`_folded`).
    folded: tuple[str, ...] = ()

    @property
    def rows(self) -> tuple[str, ...]:
        """The rows it builds, in its binding's order."""
        return tuple(self.prefix.split(JOIN))

    @property
    def joint(self) -> bool:
        """Whether they are several, joined into one reaction."""
        return JOIN in self.prefix


Policy = Callable[[Statement, pysb.Model, str], Emission]

#: Registered entries, keyed ``(statement class name, policy)``. The class NAME, not the class,
#: so a provenance record restores without importing the class that wrote it.
REGISTRY: dict[tuple[str, str], Policy] = {}


def mechanism(stmt_cls: type[Statement], policy: str) -> Callable[[Policy], Policy]:
    """Register one entry. Re-registering a key raises; a silent override is how two policies
    that disagree end up producing whichever model imported last."""
    key = (stmt_cls.__name__, policy)

    def register(fn: Policy) -> Policy:
        if key in REGISTRY:
            raise RuntimeError(f"mechanism {key} is already registered")
        REGISTRY[key] = fn
        return fn

    return register


def _misspelt(
    key: tuple[str, str], own: list[str], library: dict[tuple[str, str], Policy]
) -> str:
    """What the refusal of ``key`` says when its policy is named nowhere — no entry of any type
    (INDRA's own policies are entries) — with the names closest to it, the type's ``own`` first;
    empty when the policy exists, and the pair is a library gap. Counted as gaps, a misspelling
    (``indra_defualt``) would read as a missing entry."""
    from .model_edits import closest_symbols

    stmt_type, policy = key
    named = {p for _, p in library}
    if policy in named:
        return ""
    close = closest_symbols(policy, own)
    other = "" if close else f", which {stmt_type} lacks"
    close = close or closest_symbols(policy, sorted(named - set(own)))
    guess = f" (did you mean {' or '.join(map(repr, close))}{other}?)" if close else ""
    return f": no policy is named {policy!r}{guess}"


def entry_key(stmt: Statement | tuple[Statement, ...], policy: str) -> tuple[str, str]:
    """The library key of ``policy`` for ``stmt``, or for the statements a joint binding joins,
    their types joined (:data:`statements.JOIN`)."""
    over = stmt if isinstance(stmt, tuple) else (stmt,)
    return JOIN.join(type(s).__name__ for s in over), policy


def instantiate(
    stmt: Statement | tuple[Statement, ...],
    model: pysb.Model,
    policy: str,
    prefix: str,
    library: dict[tuple[str, str], Policy] = REGISTRY,
) -> Emission:
    """Apply one entry of ``library`` (the registered entries plus any the agent wrote), to a
    statement or to the statements one joint binding joins (``prefix`` ``r1+r2``). Raises :class:`MechanismError` when the pair is not in it — the agent's signal to write one."""
    key = entry_key(stmt, policy)
    if key not in library:
        known = sorted(p for c, p in library if c == key[0])
        typo = _misspelt(key, known, library)
        raise MechanismError(
            f"no mechanism {key}{typo}; the library has {known or 'none'} for {key[0]}. If none fits, "
            "write one with `mechanisms`.",
            cause="malformed_mechanism" if typo else "library_gap",
        )
    return library[key](stmt, model, prefix)


#: The size, in sympy operations, past which an expression is not expanded or factored to sign
#: it: both grow without bound on a large rate (an agent's gexpr13 ran past 20 minutes), and every
#: build reads every mechanism again. Past it a sign is read off the expression as it stands, and
#: one that cannot be counts as not shown.
SIGN_OPS = 300
#: The most terms an expansion may make (:func:`_terms`) for a sum to be expanded, or a fraction
#: factored, to sign it: a product of sums of a net rate's parts expanded or factored for minutes
#: (the review of #128's t20).
SIGN_TERMS = 64


def _sign(e: sympy.Expr) -> int | None:
    """``1`` when ``e`` is provably never negative, ``-1`` never positive, from the assumptions on
    its names and how products, powers and sums of signed terms combine; ``None`` otherwise. A
    sum is expanded only within :data:`SIGN_TERMS`; one not shown so, with each ``exp(v)`` in it,
    ``v`` never positive, read as ``1 - w``, ``w`` never negative (``1 - exp(-X/K)`` is ``w``)."""
    if e.is_nonnegative:
        return 1
    if e.is_nonpositive:
        return -1
    if isinstance(e, sympy.Mul):
        signs = [_sign(a) for a in e.args]
        return None if None in signs else math.prod(signs)
    if isinstance(e, sympy.Pow):
        base, exponent = e.args
        if exponent.is_even:
            return 1
        sign = _sign(base)
        return sign if sign == 1 or exponent.is_odd else None
    if isinstance(e, sympy.Add):
        for terms in (e, sympy.expand(e) if _terms(e, below=True) <= SIGN_TERMS else None):
            signs = {_sign(t) for t in sympy.Add.make_args(terms)} if terms is not None else {None}
            if len(signs) == 1 and None not in signs:
                return signs.pop()
        # Over one denominator: `2 + 8*u/(1 + u) - v/(1 + v)`, a bounded `x - y`, is
        # `(2 + 10*u + v + 9*u*v)/((1 + u)*(1 + v))`.
        if _terms(e) <= SIGN_TERMS:
            numerator, denominator = sympy.fraction(sympy.together(e))
            if denominator != 1 and _terms(numerator) <= SIGN_TERMS:
                signs = (_sign(sympy.expand(numerator)), _sign(denominator))
                if None not in signs:
                    return signs[0] * signs[1]
        if below := {f: 1 - sympy.Dummy(nonnegative=True) for f in e.atoms(sympy.exp)
                     if _sign(f.args[0]) == -1}:
            return _sign(e.xreplace(below))
    return None


def _terms(e: sympy.Expr, below: bool = False) -> int:
    """How many terms expanding ``e`` makes, at most: a sum's terms add, a product's multiply, a
    whole power multiplies its base's, and ``below``, a denominator's (:func:`sympy.expand`
    expands it too); read off the expression, never expanded."""
    if isinstance(e, sympy.Add):
        return sum(_terms(a, below) for a in e.args)
    if isinstance(e, sympy.Mul):
        return math.prod(_terms(a, below) for a in e.args)
    if isinstance(e, sympy.Pow) and e.exp.is_Integer and (e.exp > 0 or below):
        return _terms(e.base, below) ** abs(int(e.exp))
    return 1


def _direction(expr: sympy.Expr, symbol: sympy.Symbol) -> int | None:
    """``-1`` when ``expr`` provably never rises with ``symbol``, ``1`` when it never falls, ``0``
    when it does not change with it at all; ``None`` when neither can be shown, which includes a
    ``piecewise`` that switches on ``symbol``, whose jump its derivative does not see."""
    switches = (c for pw in expr.atoms(sympy.Piecewise) for _, c in pw.args)
    if any(symbol in getattr(c, "free_symbols", ()) for c in switches):
        return None
    return _monotone(expr, symbol)


def _monotone(e: sympy.Expr, x: sympy.Symbol) -> int | None:
    """:func:`_direction` without the piecewise test: taken apart first (:func:`_by_parts`), and
    where that does not settle it, by the sign of the derivative within :data:`SIGN_OPS`. A large
    rate is never expanded or factored, only its small parts differentiated."""
    if x not in e.free_symbols:
        return 0
    found = _by_parts(e, x)
    if found is None and sympy.count_ops(e) <= SIGN_OPS:
        found = _by_derivative(e, x)
    return found


def _by_parts(e: sympy.Expr, x: sympy.Symbol) -> int | None:
    """How ``e`` moves with ``x`` from how its parts do: a sum as all its terms agree, a product
    as each factor's move times the sign of the rest, a power as its base, signed by the exponent
    and the sign of the rest of its derivative."""
    if e == x:
        return 1
    if isinstance(e, sympy.Add):
        moves = {_monotone(t, x) for t in e.args} - {0}
        return moves.pop() if len(moves) == 1 and None not in moves else (None if moves else 0)
    if isinstance(e, sympy.Mul):
        moves = set()
        for i, factor in enumerate(e.args):
            if (move := _monotone(factor, x)) == 0:
                continue
            rest = _sign(sympy.Mul(*(f for j, f in enumerate(e.args) if j != i)))
            if move is None or rest is None:
                return None
            moves.add(move * rest)
        return moves.pop() if len(moves) == 1 else (None if moves else 0)
    if isinstance(e, sympy.Pow) and x not in e.exp.free_symbols:
        move, power, rest = _monotone(e.base, x), _sign(e.exp), _sign(e.base ** (e.exp - 1))
        return None if None in (move, power, rest) else move * power * rest
    if isinstance(e, (sympy.exp, sympy.log)):
        return _monotone(e.args[0], x)
    return None


def _vanishes(d: sympy.Expr) -> bool:
    """Whether ``d`` is 0 for every value of its names. Not where it is not 0 at one point of
    positive values, a cheap test that settles nearly every case; cancelled to lowest terms (a
    multivariate gcd, seconds on a rate's derivative) only where it is, and only within
    :data:`SIGN_OPS`: past it, by its value at two more points, which the sign prover never asks
    (it differentiates nothing so large). Read to 50 digits, "0" is relative to what ``d`` adds
    up from (:func:`_magnitude`), never absolute: a net rate of eight enzyme forms is 1e-14 at
    such a point and not 0."""
    if d == 0:
        return True
    names = sorted(d.free_symbols, key=str)
    size = _magnitude(d)
    for shift in (0.0, 0.53, 1.37):
        point = {s: 0.7 + 0.31 * i + shift * (i % 3) for i, s in enumerate(names)}
        value, scale = d.evalf(50, subs=point), size.evalf(50, subs=point)
        if value.is_finite and scale.is_finite and bool(abs(value) > 1e-30 * scale):
            return False
        if sympy.count_ops(d) <= SIGN_OPS:
            return sympy.cancel(d) == 0
    return True


def _magnitude(e: sympy.Expr) -> sympy.Expr:
    """What ``e`` adds up from: each term of a sum by its size, through products and whole
    powers, so that ``e`` far below it is its terms cancelling."""
    if isinstance(e, (sympy.Add, sympy.Mul)):
        return e.func(*(_magnitude(a) for a in e.args))
    if isinstance(e, sympy.Pow) and e.exp.is_Integer and e.exp > 0:
        return _magnitude(e.base) ** e.exp
    return sympy.Abs(e)


@lru_cache(maxsize=1024)  # a cascade's J asks one derivative again and again
def _by_derivative(e: sympy.Expr, x: sympy.Symbol) -> int | None:
    """The sign of ``e``'s derivative in ``x``, its numerator and denominator signed as they stand
    and, within :data:`SIGN_TERMS`, factored; ``0`` where it cancels; ``None`` where neither shows
    it."""
    d = sympy.diff(e, x)
    if _vanishes(d):
        return 0
    numerator, denominator = sympy.fraction(sympy.together(d))
    forms = [(numerator, denominator)]
    if _terms(numerator) + _terms(denominator) <= SIGN_TERMS:
        forms.append((sympy.factor(numerator), sympy.factor(denominator)))
    for n, den in forms:
        if (sn := _sign(n)) is not None and (sd := _sign(den)) is not None:
            return sn * sd
    return None


def bind(
    model: pysb.Model,
    emission: Emission,
    binding: dict[str, str | float],
    merged: dict[str, object] | None = None,
    species=frozenset(),
    inputs=frozenset(),
) -> Emission:
    """Replace parameters a row minted (``<prefix>_<kind>``) by a SHARED one or a NUMBER.

    Every row mints its own rate constants, so one rate a model uses in many reactions became
    many estimated parameters: one constant shared by many steps of the same kind, or a fixed rate
    the problem ships. A string binds the kind to that id: a parameter an earlier row bound, or a
    new one of that name — which reconcile then takes from the problem's own row when the problem
    ships it. A number pins the kind to that value; it is no longer estimated. Any other string is
    an EXPRESSION over such ids (an off-rate written ``KD*kf_on``), each name resolved as a shared
    id is, so the parameters are the problem's own and keep their rows. Bound for every entry
    alike, INDRA's and written ones, so no entry needs sharing of its own. What a row no longer
    reads stays behind unreferenced, and the SBML export drops it (as it drops a written
    mechanism's base constant).

    ``merged`` carries, across the rows of one model, each name an earlier binding renamed or
    replaced to what now stands for it, so a row that names another row's parameter shares what
    that row reads, whichever order they bind in. ``species`` are the ids the model names amounts
    by, the entity map's and ``amounts``', so no binding reads one (:func:`_not_a_parameter`);
    ``inputs`` the condition inputs no agent stands for, which a binding reads.
    """
    merged = {} if merged is None else merged
    mint = emission.prefix.replace(JOIN, "_")
    minted = {name.removeprefix(f"{mint}_"): name for name in emission.parameters}
    unknown = sorted(set(binding) - set(minted))
    if unknown:
        raise MechanismError(
            f"row {emission.prefix!r} binds {unknown}, but its mechanism makes only "
            f"{sorted(minted)}"
        )
    parameters = []
    for kind, name in minted.items():
        if kind not in binding:
            parameters.append(name)
            continue
        old, target = model.parameters[name], binding[kind]
        if isinstance(target, bool) or not isinstance(target, (str, int, float)):
            raise MechanismError(f"row {emission.prefix!r} binds {kind!r} to {target!r}")
        if isinstance(target, str) and not _IDENTIFIER.fullmatch(target):
            new, names = _bound_expression(
                model, name, target, emission.prefix, merged, species, inputs
            )
            # A binding that scales the row's own constant (`kf="r1_kf*(1 + D)"`)
            # keeps that constant, and a row naming it shares the constant, not the scaling.
            if old not in new.expr.free_symbols:
                merged[name] = new
            _redirect(model, old, new)
            parameters += [n for n in names if n not in parameters]
            continue
        if isinstance(target, str):
            _not_a_parameter(model, target, emission.prefix, name, species, inputs)
            existing = _held(model, target, merged)
            if existing is None:
                merged[name] = old
                old._export = False  # INDRA builds with PySB's export off; see `_indra`
                old.rename(target)
                # A new shared id starts where any new name does (an entity-map `initial` or
                # `formula` names one at reconcile's seed too), not at the 1.0 the row minted:
                # reconcile fixes a starting-amount parameter that is exactly 1 as a unit
                # normalisation, so a shared rate also read by an `initial` was fixed or
                # estimated depending on which row named it first.
                from .reconcile import SEED_INITIAL_VALUE

                old.value = SEED_INITIAL_VALUE
                parameters.append(target)
                continue
            new = existing
        else:
            new = pysb.Expression(f"{name}_pinned", sympy.Float(target), _export=False)
            _add(model, new)
        _redirect(model, old, new)
        merged[name] = new
        if isinstance(target, str):
            parameters.append(target)
    return replace(emission, parameters=tuple(parameters), bound=dict(binding))


#: A name a rate or a binding reads, or a mechanism declares: ASCII, as SBML ids are.
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*", re.ASCII)


def _not_a_parameter(
    model: pysb.Model, ident: str, prefix: str, name: str, species=frozenset(), inputs=frozenset()
) -> None:
    """Refuse a binding that reads ``ident`` as a parameter when it names something else: a
    molecule or one of ``species``, the ids the model names amounts by (a parameter of its name
    clashed with it in the SBML), a starting amount ``<x>_init`` (the seed made it again, a
    duplicate in PySB), a rate function, or ``time`` (which BioNetGen refused as a parameter
    name); an expression the model builds, a row's rate (whose inputs the reading row would read
    unnamed) or a value a binding pinned; or the name a chain's net rate reads an implied regulator
    by; or a name the model builds for itself (``__s0``, a species of the export). A row's own
    ``<prefix>_init`` constant is shared like any other. A molecule that
    is one of ``inputs`` is a condition input a row stated as an agent: its refusal says so."""
    held = model.components.get(ident)
    instead = ""
    if ident.startswith("__"):
        raise MechanismError(
            f"row {prefix!r} binds {name!r} over {ident!r}, a name the model builds for itself (a "
            "species in the exported model), not a parameter: a binding reads parameters, a shared "
            "id, a problem parameter, a condition-table input; an amount enters through a row"
        )
    if REGULATOR_NAME.fullmatch(ident):
        raise MechanismError(
            f"row {prefix!r} binds {name!r} over {ident!r}, the name a chain's net rate reads an "
            "implied regulator by; a binding reads parameters: a shared id, a problem parameter, a "
            "condition-table input"
        )
    if isinstance(held, pysb.Expression):
        raise MechanismError(
            f"row {prefix!r} binds {name!r} over {ident!r}, an expression the model builds (a "
            "row's rate, or a value a binding pinned), not a parameter: a rate read through a "
            "binding would carry its row's inputs into this one unnamed. A binding reads "
            "parameters: share another row's constant by its name (`<prefix>_kf`), a problem "
            "parameter, a condition-table input"
        )
    if isinstance(held, pysb.Monomer):
        what = "a molecule"
        if ident in inputs:
            instead = (
                f" `{ident}` is a condition input: drop it from the statement and read it in the "
                f'binding, `{name.removeprefix(f"{prefix}_")}="k*{ident}"`.'
            )
    elif ident in species:
        what = "a species"
        instead = (
            f" `{ident}` is the amount of the agent the entity map, `amounts` or a seed at its id "
            "maps it to, read by that agent's own name and sites, not by this id."
        )
    elif isinstance(held, pysb.Parameter):
        return
    elif ident.endswith("_init"):
        what = "a starting amount"
        instead = " `<name>_init` is the amount a species starts at, which only `seeds` declares."
    elif held is not None:
        what = f"the model's {type(held).__name__.lower()}"
    elif ident == "time":
        what = "time"
    elif ident in _RATE_FUNCTIONS:
        what = "a function"
    else:
        return
    raise MechanismError(
        f"row {prefix!r} binds {name!r} over {ident!r}, which names {what}, not a parameter. A "
        "binding reads parameters: a shared id, a problem parameter, a condition-table input."
        f"{instead} A rate that reads an amount or `time` is a written mechanism, a scheme's "
        "(`amount(<pattern>)`)"
    )


def _held(model: pysb.Model, name: str, merged: dict[str, object]):
    """The component a shared id names now: what an earlier binding renamed or replaced it by,
    followed on, else the parameter or expression of that name; ``None`` when nothing holds it."""
    component = None
    while name in merged and merged[name] is not component:
        component = merged[name]
        name = component.name
    if component is not None:
        return component
    return model.parameters.get(name) or model.expressions.get(name)


def _shared(model: pysb.Model, name: str, merged: dict[str, object]):
    """The component a shared id names, made at reconcile's seed when nothing holds it yet."""
    existing = _held(model, name, merged)
    if existing is None:
        from .reconcile import SEED_INITIAL_VALUE

        existing = pysb.Parameter(name, SEED_INITIAL_VALUE, _export=False)
        _add(model, existing)
    return existing


def _bound_expression(
    model: pysb.Model,
    name: str,
    text: str,
    prefix: str,
    merged: dict[str, object],
    species=frozenset(),
    inputs=frozenset(),
):
    """``text`` as an Expression over shared ids, named after the parameter it replaces."""
    try:
        trial = parse_rate(text)
    except MechanismError:
        raise MechanismError(
            f"row {prefix!r} binds {name!r} to {text!r}, which is no expression: a binding is a "
            "shared id (`k_on`), a number, or arithmetic over ids and numbers with "
            "exp/log/sqrt/piecewise (`KD*kf_on`)"
        ) from None
    tokens = _RATE_TOKENS.findall(text)
    names = sorted({t for t in tokens if _IDENTIFIER.fullmatch(t)} - set(_RATE_FUNCTIONS))
    for n in names:
        _not_a_parameter(model, n, prefix, name, species, inputs)
    value = over(trial, {n: _shared(model, n, merged) for n in names})
    expression = pysb.Expression(f"{name}_bound", value, _export=False)
    _add(model, expression)
    return expression, names


def _redirect(model: pysb.Model, old, new) -> None:
    """Point every rule rate and expression that reads ``old`` at ``new``, except ``new`` itself:
    a binding may read the parameter it replaces (``kf="r1_kf*(1 + D)"`` scales the row's own
    constant), and redirecting that read into ``new`` made it read itself, which PySB met as a
    recursion with no bottom."""
    for rule in model.rules:
        if rule.rate_forward is old:
            rule.rate_forward = new
        if rule.rate_reverse is old:
            rule.rate_reverse = new
    for expression in model.expressions:
        if expression is not new and old in expression.expr.free_symbols:
            expression.expr = expression.expr.xreplace({old: new})


#: What a written rate may contain besides names: numbers, arithmetic, parentheses, commas, and
#: the comparisons a ``piecewise`` condition makes. A rate is parsed by sympy, which evaluates
#: text, so it is checked against this first and every name in it against the ones the mechanism
#: allows. ASCII only: Python reads a name by its NFKC form, so `chr` with a full-width letter
#: passed as a name of its own and called the builtin.
_RATE_TOKENS = re.compile(
    r"\s+|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[A-Za-z_]\w*|[<>]=?|[-+*/^(),]", re.ASCII
)


def _piecewise(*args) -> sympy.Expr:
    """Antimony's and SBML's ``piecewise(value, condition, ..., otherwise)``: the first value whose
    condition holds, else the last argument (0 without one). A switch the rate itself makes — a
    transmission rate that steps on an estimated day, a term on only while a dose is applied — is
    the modeller's claim like any other rate, which is why it is written here and never held as an
    input (PEtab-MCP#30). Raises ``TypeError`` (refused by :func:`parse_rate` as a rate that does
    not read) for a condition that is no comparison."""
    pairs = [(args[i], args[i + 1]) for i in range(0, len(args) - 1, 2)]
    otherwise = args[-1] if len(args) % 2 else sympy.Integer(0)
    if not pairs or not all(isinstance(c, sympy.core.relational.Relational) for _, c in pairs):
        raise TypeError("piecewise(value, condition, ..., otherwise): conditions compare")
    return sympy.Piecewise(*pairs, (otherwise, True))


_RATE_FUNCTIONS = {"exp": sympy.exp, "log": sympy.log, "sqrt": sympy.sqrt, "piecewise": _piecewise}


def over(expr: sympy.Expr, components: dict) -> sympy.Expr:
    """``expr``, read over plain names, with each name its component in ``components``, every
    comparison and ``piecewise`` kept as written. A PySB parameter is positive to sympy from the
    value it is seeded with, so read over it ``ko > 0`` was decided there: a binding
    ``piecewise(0, ko > 0, 1)`` raised, and a rate's ``piecewise(.., g <= 0, ..)`` lost the branch
    every condition with ``g`` at 0 takes."""
    if isinstance(expr, sympy.Symbol):
        return components.get(expr.name, expr)
    if not expr.args:
        return expr
    args = [over(a, components) for a in expr.args]
    if isinstance(expr, (sympy.core.relational.Relational, sympy.Piecewise)):
        return expr.func(*args, evaluate=False)
    return expr.func(*args)


#: What an id of the problem is (``problem_ids`` of :func:`written`). A rate reads none of them.
SHIPPED, CONDITION, SPECIES = (
    "a parameter the problem ships",
    "a condition input",
    "a species of the entity map",
)


def _how_ids_enter(names, problem_ids: dict[str, str]) -> list[str]:
    """How each of ``names`` that is an id of the problem enters a rate instead. A starting
    amount (``<x>_init``) is not offered the binding: it is read as the amount itself."""
    bound = [
        n for n in names if problem_ids.get(n) in (SHIPPED, CONDITION) and not n.endswith("_init")
    ]
    species = [n for n in names if problem_ids.get(n) == SPECIES]
    return [
        f"{', '.join(f'`{n}` is {problem_ids[n]}' for n in bound)}. A problem parameter or "
        "condition input enters through a row's binding: declare a parameter of your own and "
        f'bind it in the binding of each row that uses it, `K={bound[0]}` '
        f'(`bindings={{"r1": "<policy> K={bound[0]}"}}`), or `kf="k*{bound[0]}"`.'
        if bound else "",
        f"{', '.join(f'`{n}`' for n in species)}: {SPECIES}, read as the amount of the agent it "
        "maps to, written by that agent's own name and sites, not by this id: "
        "`amount(<pattern>)`."
        if species else "",
    ]


def refuse_rate_names(
    rate: str,
    policy: str,
    unknown: list[str],
    allowed: list[str],
    roles,
    problem_ids: dict[str, str] | None = None,
) -> None:
    """Refuse a scheme's rate naming ``unknown``, names other than the ``allowed``, with the closest
    allowed ones; and for a starting amount, an id of the problem or one of the ``roles``, how it
    reads an amount."""
    from .model_edits import closest_symbols

    problem_ids = problem_ids or {}
    inits = [n for n in unknown if n.endswith("_init")]
    bare = [n for n in unknown if n in roles]
    new = [n for n in unknown if n not in (*inits, *bare, *problem_ids) and n != "amount"]
    close = [
        f"{u} -> {' or '.join(map(repr, c))}"
        for u in new
        if (c := closest_symbols(u, allowed + list(_RATE_FUNCTIONS)))
    ]
    sentences = [
        f"rate {rate!r} of {policy!r} may name only {allowed}, `amount(<pattern>)` and "
        f"exp/log/sqrt/piecewise; it names {unknown}.",
        *_how_ids_enter(unknown, problem_ids),
        "It reads an amount only as `amount(<pattern>)`, a role's too.",
        f"Did you mean: {'; '.join(close)}?" if close else "",
        f"{inits}: `<name>_init` is the amount a species starts at, and a rate does not read it; "
        "read the amount itself, `amount(<pattern>)`." if inits else "",
        f"Write {', '.join(f'`amount({r})`' for r in bare)}." if bare else "",
        "Declare each new constant in the mechanism's `parameters`; it is minted per row as "
        "`<prefix>_<name>`." if new else "",
    ]
    raise MechanismError(" ".join(s for s in sentences if s))


#: Names a written mechanism's parameter may not take: what a rate reads otherwise, and the
#: components the mechanism builds beside its parameters (``<prefix>_rate``; a scheme's rules
#: ``<prefix>_r<i>`` and rates ``<prefix>_rate<i>_<j>``).
_TAKEN = re.compile(
    rf"time|amount|exp|log|sqrt|piecewise|rate(?:\d+_\d+\w*)?|r\d+|{REGULATOR_NAME.pattern}"
)


def refuse_declared(policy: str, declared, roles) -> None:
    """Refuse ``declared`` parameters that cannot be new constants: a name no SBML id takes, or
    one the rate reads otherwise (a role, a list role by position) or a component the mechanism
    builds takes."""
    bad = sorted(n for n in declared if not _IDENTIFIER.fullmatch(n) or keyword.iskeyword(n))
    if bad:
        raise MechanismError(
            f"{policy!r} declares {bad} in `parameters`: a parameter is named by ASCII letters, "
            "digits and `_`, not starting with a digit and no Python keyword (`k_1`, not `k-1`)"
        )
    role = re.compile(rf"(?:{'|'.join(map(re.escape, roles))})(?:_\d+)?") if roles else None
    taken = sorted(n for n in declared if _TAKEN.fullmatch(n) or (role and role.fullmatch(n)))
    if taken:
        raise MechanismError(
            f"{policy!r} declares {taken} in `parameters`, names taken already: `time`, `amount` "
            "and exp/log/sqrt are the rate's own, a role is read as an amount, `inhibited_by` "
            "and its kin name a chain's implied regulators, and `rate`, "
            "`r<i>` and `rate<i>_<j>` name what the mechanism builds. Name each "
            f"apart, e.g. `k_{taken[0]}`"
        )


def refuse_unread(policy: str, declared, named) -> None:
    """Refuse ``declared`` parameters the rate never ``named``: each would be a parameter of every
    row that nothing reads."""
    if unread := sorted(set(declared) - set(named)):
        raise MechanismError(
            f"{policy!r} declares {unread} in `parameters`, which its rate never names: each would "
            "be a parameter of every row that nothing reads. Name it in the rate or leave it out"
        )


def parse_rate(text: str) -> sympy.Expr:
    """``text`` as ONE sympy expression, each name in it a placeholder symbol and
    exp/log/sqrt/piecewise the functions: what a rate, or a binding's expression, must read as before its names become
    components. Checked against :data:`_RATE_TOKENS` first, since sympy evaluates the text.
    Raises :class:`MechanismError` saying how to write it."""
    tokens = _RATE_TOKENS.findall(text)
    if "".join(tokens) != text:
        raise MechanismError(
            f"rate {text!r} holds characters no rate takes: names, numbers, `+ - * / ^`, "
            "parentheses, commas only between a function's arguments, and `< <= > >=` only in a "
            "piecewise condition"
        )
    names = {t for t in tokens if _IDENTIFIER.fullmatch(t)} - set(_RATE_FUNCTIONS)
    try:
        value = sympy.sympify(
            text.replace("^", "**"),
            locals={**{n: sympy.Symbol(n) for n in names}, **_RATE_FUNCTIONS},
        )
    except (sympy.SympifyError, SyntaxError, TypeError, ValueError, AttributeError):
        value = None
    if not isinstance(value, sympy.Expr):
        raise MechanismError(
            f"rate {text!r} does not read as one expression: write `*` between factors "
            "(`kcat*Km`, not `kcat Km` or `2kcat`), apply a function to its argument "
            "(`exp(-k*time)`), join terms instead of listing them with commas, and compare only "
            "in a piecewise condition (`piecewise(k_0, time < t_1, k_1)`)"
        )
    return value


def written(definition: dict, problem_ids: dict[str, str] | None = None) -> Policy:
    """Compile a mechanism the agent wrote: of one row, the rules of its ``scheme``
    (:func:`schemes.compile_scheme`); of the rows a joint binding joins (``statement_type``
    ``Phosphorylation+Phosphorylation``), its one rule (:func:`schemes.joint_scheme`), where its
    reaction is theirs added up (:func:`_coarse_grained`).

    BioNetGen multiplies a rate by the amount of all its rule takes, so one that stays non-negative
    can never drive an amount negative, and by nothing else. A rate names the definition's
    ``parameters``, each minted as ``<prefix>_<name>`` (and shared by a row's binding,
    :func:`bind`); ``amount(<pattern>)``, over joined rows of a role, as its row writes it, by the
    row's position (``enz_0``), bare where the rows fill it alike, a list role by its item's first
    (``obj_from_0_1``); ``time``; exp, log, sqrt, and ``piecewise(value, condition, ...,
    otherwise)``, its conditions comparisons over the same names (:func:`_piecewise`).

    Each joined row is a step of the reaction or driven by what the rate reads (RAF); and each
    driver the rate reads is the regulator of that reaction the chain implies, which the reaction's
    net rate signs.

    ``problem_ids`` (id to :data:`SHIPPED`, :data:`CONDITION` or :data:`SPECIES`) are names no
    rate reads and no declared parameter takes: a refusal naming one says how it enters instead,
    through a row's binding or as an amount.
    """
    stmt_type, policy = definition["statement_type"], definition["policy"]
    types = stmt_type.split(JOIN)
    if (stmt_type, policy) in REGISTRY:
        raise MechanismError(f"{(stmt_type, policy)} is a built-in mechanism; name yours apart")
    try:
        roles = [r for t in types for r in statement_roles(t)]
    except NotAStatementName:
        raise MechanismError(
            f"{stmt_type!r} is no statement type, nor several joined by {JOIN!r}; "
            "`list_mechanisms` names them"
        ) from None
    if not definition.get("scheme"):
        raise MechanismError(f"{policy!r} gives no `scheme`")
    if len(types) > 1:
        roles = sorted({*roles, *(f"{r}_{i}" for i, t in enumerate(types)
                                  for r in statement_roles(t))})
    declared = list(definition.get("parameters") or [])
    refuse_declared(policy, declared, roles)
    if shadow := sorted(set(declared) & set(problem_ids or {})):
        raise MechanismError(
            " ".join(
                [
                    f"{policy!r} declares {shadow} in `parameters`, each a new parameter minted "
                    "per row as `<prefix>_<name>`: name yours apart.",
                    *(h for h in _how_ids_enter(shadow, problem_ids) if h),
                ]
            )
        )
    if len(types) == 1:
        from .schemes import compile_scheme

        return compile_scheme(definition, problem_ids)
    scheme, names = joint_scheme(definition, roles, problem_ids), set(declared)
    parse_rate(scheme.rate)

    def policy_fn(
        chain: tuple[Statement, ...], model: pysb.Model, prefix: str
    ) -> Emission:
        joint = scheme.over(chain, prefix)
        tokens, value = {*joint.reads, *joint.given}, parse_rate(joint.runs)
        (drivers, composed, folded, steps, undone, (acts, constant), net,
         (left, right)) = _coarse_grained(chain, prefix, model, joint)
        mint = prefix.replace(JOIN, "_")
        from .schemes import (
            _agents,
            _role_names,
            _which,
            empty_role,
            role_agents,
        )

        params = {n: pysb.Parameter(f"{mint}_{n}", 1.0, _export=False) for n in sorted(names)}
        agents, filled = _agents(chain), _role_names(chain)

        def spelt(role: str, i: int) -> list[str]:
            """How the rate reads statement ``i``'s ``role``: whole, else each item of a list."""
            got = role_agents(chain[i])
            return [f"`{role}_{i}`"] if role in got else [
                f"`{k}_{i}`" for k in got if k.rpartition("_")[0] == role]

        if twice := next((t for t in sorted(tokens) if t in filled and t not in agents), None):
            raise MechanismError(
                f"rate of {policy!r}: `{twice}` is "
                f"{' and '.join(sorted({a.name for a in filled[twice]}))} in the joined "
                "statements: write which, by its statement's position, a list role's item first: "
                + ", ".join(k for i in range(len(chain)) for k in spelt(twice, i))
            )
        if missing := sorted(set(tokens) - set(agents)):
            stmt, role = _which(chain, missing[0])
            at = next(i for i, s in enumerate(chain) if s is stmt)
            if each := spelt(role, at):
                raise MechanismError(
                    f"binding {prefix!r}: the rate of {policy!r} reads `{missing[0]}`, which holds "
                    f"{len(each)} agents: read each by its item, then its statement's position: "
                    + ", ".join(each))
            if each := [k for i in range(len(chain)) for k in spelt(role, i)]:
                raise MechanismError(
                    f"binding {prefix!r}: the rate of {policy!r} reads `{missing[0]}`, which row "
                    f"{prefix.split(JOIN)[at]!r} leaves empty: read the {role} of the row naming "
                    "it, by its item, then its row's position: " + ", ".join(each))
            raise MechanismError(
                empty_role(prefix, f"the rate of {policy!r}", stmt, role)
                + "; a role holding several agents is read by position (`obj_from_0`" + (
                    ", then its row's, `obj_from_0_1`)" if len(chain) > 1 else ")")
            )
        from .constraints import _subjects
        from .statements import taken_and_made

        rows = prefix.split(JOIN)
        read_by = {name_key(agents[s.name]) for s in value.free_symbols if s.name in agents}
        takes = composed.takes

        role = partial(_role_of, agents.items())

        def by_role(x: Agent, others=(), so: str = "") -> str:
            also = "".join(f", or {_agent_said(y)} by its (`{r}`)" for y in others
                           if (r := role(y)) and name_key(y) != name_key(x))
            return (f"read it by its role (`{r}`){also}{so}, or bind the row apart"
                    if (r := role(x)) else "no role holds it: bind the row apart")

        stated: dict[str, list[Agent]] = {}
        taken, formed = ({i for x in xs for i in net.forms(x)} for xs in (
            takes, [m for m, e in composed.makes if e > 0]))

        for agent, _, effect in drivers:
            if not taken & net.forms(agent) and name_key(agent) in read_by:
                stated.setdefault(RECORDED[effect.sign], []).append(agent)
        stand = net.standing(acts, [taken_and_made(row)[0] for row in chain])

        # What a row takes that none makes is there from outside.
        folded = folded - {_n(t.name) for k, row in enumerate(chain)
                           for t in [*taken_and_made(row)[0], *_subjects(row)]
                           if not net.fed(t, k)}
        its = sorted(s.name for s in value.free_symbols if s.name in agents)
        led = stand(read := [agents[name] for name in its])
        # An enzyme of its own kind turns it in both states.
        turning = {_n(x.name) for k in steps for x in _subjects(chain[k])}

        def both(x: Agent) -> list[str]:
            """The molecule ``x`` as the reaction takes it and as it makes it, where ``x`` counts
            these alike."""
            on = net.counted(x)
            its = [{_agent_said(y): _states(y) for y in _molecules(xs) if _n(y.name) == _n(x.name)}
                   for xs in (takes, [m for m, e in composed.makes if e > 0])]
            if _n(x.name) in turning or not (on & taken - formed and on & formed - taken) or (
                    [*its[0].values()] == [*its[1].values()]):
                return []
            return [next(iter(of)) for of in its if of]

        if got := next(((x, *of) for x in read if (of := both(x))), None):
            x, of, to = got
            raise MechanismError(
                f"binding {prefix!r}: its rate reads {_agent_said(x)}, which counts both the {of} "
                f"its reaction takes and the {to} it makes: write one of the two in the row it is "
                "read from")

        ends = {_n(x.name) for x in _molecules([*takes, *(m for m, _ in composed.makes)])}
        for name, held, up, down in [] if net.large else net.supply(ends):
            if x := next((x for x in read if net.forms(x) & held), None):
                raise MechanismError(
                    f"binding {prefix!r}: its rate reads {_agent_said(x)}, and how much {name} "
                    f"there is follows from its rows {[rows[i] for i in up]}, which make it, and "
                    f"{[rows[i] for i in down]}, which remove it: leave it out of the rate, or "
                    "bind those apart")

        def vain(xs: Iterable[Agent]) -> list[int]:
            """The rows changing nothing that drives the reaction but what of ``xs`` there is."""
            return [j for j in range(len(chain)) if not net.leads_on(j, xs)]

        def unled(led: set[int]) -> list[int]:
            """The rows an amount read would have to stand for that none of those ``led`` does."""
            return [k for k, of in enumerate(acts)
                    if k not in steps | led and (of or k not in constant)]

        def otherwise(names: Iterable[str], ok=lambda xs: True) -> str:
            """What else the rate could read that builds, and so that ``ok``: all there is of one
            of the molecules ``names`` in place of a state of it, or one amount of it less."""
            whole = {x.name: x for x in agents.values() if name_key(x) == name_key(Agent(x.name))}
            return next((said for y in read if y.name in names for said, xs in (
                *((f"read {_agent_said(x)} (`{role(x)}`) in place of {_agent_said(y)}",
                   [x if z is y else z for z in read])
                  for x in [whole.get(y.name)] if x and name_key(x) not in read_by),
                (f"leave {_agent_said(y)} out of the rate", [z for z in read if z is not y]))
                if not (vain(xs) or unled(stand(xs))) and all(net.counts(x, xs) for x in xs)
                and ok(xs)), "")

        apart = unled(led)
        # What a row would count by, were it read.
        undone = {k: [x for t, m in [taken_and_made(chain[k])] for x in [*t, *(y for y, _ in m)]
                      if role(x) and net.drives(k, [x])]
                  for k in range(len(chain)) if k not in steps and not net.drives(k, read)}
        if undone and (not apart or not all(undone.values())):
            its = [k for k, of in undone.items() if not apart or not of]
            moved = {name_key(x): x for k in its for x in undone[k]}
            more = ", ".join(f"{_agent_said(x)}, `{r}`" for x in moved.values() if (r := role(x)))
            raise MechanismError(
                f"binding {prefix!r}: running steadily, more of what rows "
                f"{[rows[k] for k in its]} do changes neither how fast `{joint.line.text}` runs "
                "nor, in a way that would, anything its rate reads: "
                + (f"read what they do change ({more}), or " if more else "") + _ONE_FORM)
        idle = vain(read)
        if turned := [k for k in idle if k not in steps and net.turning[k]]:
            of = [*{name_key(x): x for k in turned for x in net.turning[k]}.values()]
            less = [_written_in(x, {key for key in _states(x) if not any(
                net.restates(k, _written_in(x, {key})) for k in turned)}) for x in of]
            # Its scheme may leave out a state the reaction does not turn itself.
            free = all(_states(y).get(key, v) == v for x, z in zip(of, less)
                       for y, _ in composed.makes if y.name == x.name
                       for key, v in _states(x).items() if key not in _states(z))
            form = " + ".join(
                str(pysb.ComplexPattern(agent_pattern(model, x), None)) for x in less)
            sides = "on both its sides, " * any(
                y.name == x.name for x in of for y, _ in composed.makes)
            raise MechanismError(
                f"binding {prefix!r}: its reaction goes by how much "
                f"{' and '.join(map(_agent_said, of))} there is, as its scheme writes that, and "
                f"all rows {[rows[k] for k in turned]} do is turn it from or into another state: "
                + f"write `{form}` for it in its scheme, {sides}or " * free + "bind them apart")
        if idle:
            on = {x.name for k in idle for t, m in [taken_and_made(chain[k])]
                  for x in [*t, *(y for y, _ in m)]}
            more = otherwise(on) or "read what acts on that, if anything does, in place of it"
            raise MechanismError(
                f"binding {prefix!r}: given how much "
                + " and ".join(_agent_said(x) for x in (
                    [x for x in read if x.name in on] or read))
                + f" there is, which its rate reads, rows {[rows[k] for k in idle]} change nothing "
                f"else that drives its reaction: {more}, or bind them apart")
        if apart:
            its = {name_key(x): x for x in [*(x for k in apart for x in acts[k]), *agents.values()]}

            def asks(k: int, x: Agent) -> str | None:
                """What reading ``x`` too asks for, None where some row would change only that."""
                if not vain([*read, x]) and net.counts(x, [*read, x]):
                    return ""
                for y in read:
                    less = [x, *(z for z in read if z is not y)]
                    if not vain(less) and net.counts(x, less) and k in stand(less):
                        return f" in place of {_agent_said(y)}"
                return None

            by = [(x, stand([*read, x])) for x in its.values()]
            able = [(bool(so), k, x) for k in apart for x, on in by
                    if k in on and (so := asks(k, x)) is not None]
            more, k = min(((more, k) for more, k, _ in able), default=(False, apart[0]))
            of = [x for *way, x in able if way == [more, k]]
            # That which most of them go by first.
            most = {name_key(x): len(on & {*apart}) for x, on in by}
            of = sorted([x for x in of if not both(x)] or of, key=lambda x: -most[name_key(x)])
            # One that only rows folded into the rate make is there by none.
            of = [x for x in of if net.flows_in(x)] or of
            own = ", an input of it," if of and name_key(of[0]) in {
                name_key(x) for x in [*acts[k], *taken_and_made(chain[k])[0]]} else ""
            raise MechanismError(
                f"binding {prefix!r}: row {rows[k]!r} folds into its rate with nothing carrying "
                "its effect: "
                + (f"{_agent_said(of[0])}{own} is read nowhere: "
                   + f"write it as {' or '.join(both(of[0]))} and " * bool(both(of[0]))
                   + by_role(of[0], of, asks(k, of[0]))
                   if of else "it acts by nothing a rate reads: bind it "
                   + "".join(f"and the rows making or taking {x.name} " for x in acts[k][:1])
                   + "apart"))
        if idle := next((x for x in read if not (
                net.counts(x, read) or net.forms(x) & (taken | formed))), None):
            raise MechanismError(
                f"binding {prefix!r}: its rate reads {_agent_said(idle)}, which drives its "
                "reaction by none of its rows: leave it out")
        # How the rate would read something for it to do the other way.
        instead = {name_key(x): otherwise(
            {y.name for y in read if y is not x} & {
                a.name for row in by for a in named_agents(chain[rows.index(row)])} - {x.name},
            lambda xs, x=x, by=by, sign=effect.sign: net.sign(
                x, {rows.index(row) for row in by} if net.forms(x) & (taken | formed) else None, xs
            ).sign == -sign)
            for x, by, effect in drivers if effect.sign and name_key(x) in read_by}
        position = {
            name_key(a): f"{kind}_{i}" for kind, xs in stated.items() for i, a in enumerate(xs)
        }
        at = {form: p for form, p in position.items() if form in read_by}
        observables: dict[tuple[str, str], pysb.Observable] = {}

        def amount(name: str, match: str) -> pysb.Observable:
            read_as = at.get(name_key(agents[name]), name)
            return observables.setdefault((read_as, match), pysb.Observable(
                f"{mint}_{'each_' * (match == 'species')}{read_as}",
                pysb.ComplexPattern(agent_pattern(model, agents[name]), None), match=match,
                _export=False))

        amounts = {name: amount(name, "molecules") for name in sorted({*joint.reads})}
        # What the rule only gives back turns it as BioNetGen runs it: once a species, and two
        # alike in either order.
        turned = [amount(name, "species") for name in joint.given]
        alike = math.prod(math.factorial(n) for n in Counter(turned).values())
        _add(model, *params.values(), *observables.values())
        read = {**params, **amounts, "time": time}
        coefficient = sympy.Mul(sympy.Rational(1, alike), *turned, over(sympy.sympify(
            joint.rate, locals={**{n: sympy.Symbol(n) for n in read}, **_RATE_FUNCTIONS}), read))
        expression = pysb.Expression(f"{mint}_rate", coefficient, _export=False)
        rule = pysb.Rule(f"{mint}_r0", RuleExpression(ReactionPattern(left), ReactionPattern(right),
                                                      False), expression,
                         delete_molecules=joint.line.delete_molecules, _export=False)
        _add(model, expression, rule)
        return Emission(
            (stmt_type, policy),
            prefix,
            rules=(rule.name,),
            parameters=tuple(p.name for p in params.values()),
            implied={kind: [a.to_json() for a in given] for kind, given in stated.items()},
            drivers=tuple({"agent": a.to_json(), "rows": by, "sign": effect.sign,
                           "instead": instead.get(name_key(a), "")} for a, by, effect in drivers),
            unfollowed=net.large,
            unsolved=tuple(dict.fromkeys(_agent_said(a) for a, _, effect in drivers if (
                Effect.UNSOLVED in effect) and name_key(a) in read_by)),
            steps=tuple(rows[i] for i in sorted(steps)),
            reaction=composed.to_json(),
            folded=tuple(sorted(folded)),
        )

    policy_fn.indra_policy = "default"
    policy_fn.joint = scheme
    return policy_fn


def refuse_unnamed(
    prefix: str, stmt: Statement | tuple[Statement, ...], reads: str, agent: Agent
) -> None:
    """Refuse row ``prefix``'s mechanism reading ``agent`` (``reads`` says where) because ``stmt``,
    or no statement of the tuple a joint binding joins, names it: the statement is the claim behind
    the rate, so what drives it is a row of its own joined to it (:func:`_coarse_grained`)."""
    from .notation import agent_text

    over = stmt if isinstance(stmt, tuple) else (stmt,)

    def noted(agent: Agent) -> str:
        try:
            return agent_text(agent.to_json())
        except ValueError:  # what the notation cannot write
            return agent.name

    from .constraints import _subject
    from .statements import taken_and_made

    listed = ", ".join(dict.fromkeys(noted(a) for s in over for a in named_agents(s)))
    head = (f"row {prefix!r}: {reads} reads {noted(agent)}, which its statement does not name. A "
            f"rate reads only the agents its statements name ({listed}). ")
    if len(over) == 1 and re.search(r"_\d+$", agent.name):  # a joint binding's role, positioned
        raise MechanismError(
            head + f"A role's position (`{agent.name}`) names a row of a joint binding; a lone row "
                   f"reads its roles bare (`{re.sub(r'_[0-9]+$', '', agent.name)}`)")
    target = next((x for s in over for x in (_subject(s), *taken_and_made(s)[0]) if x), None)
    if target is None:  # a synthesis from nothing: no agent of it a row could drive
        made = next((a.name for s in over for a, effect in taken_and_made(s)[1] if effect > 0),
                    "it")
        raise MechanismError(
            head + f"It has no subject or reactant a row could drive: give it the "
            f"subject that makes {made} (`TF increases {made}`), write what {agent.name} does to "
            f"that subject as a row of its own (`x: {noted(agent)} inhibits TF`), join them in "
            f"one binding, and read it by its role (`subj_0`)"
        )
    raise MechanismError(
        head + f"Write what {agent.name} does as a row of its own driving this one (`x: "
        f"{noted(agent)} inhibits {target.name}`), join the two in one binding (`bindings="
        f"{{\"x+{prefix}\": ...}}`), and read it by its role (`subj_0`)"
    )


def assemble(
    built: list[Binding],
    entities: dict[str, Agent] | None = None,
    library: dict[tuple[str, str], Policy] = REGISTRY,
    inputs=frozenset(),
) -> tuple[pysb.Model, list[Emission]]:
    """The whole model the bindings ``built`` make, and each one's emission.

    ``entities`` (species id to ``Agent``, from the problem's entity map) joins the monomer
    pass, so a species the problem observes has its monomer and sites even when no row names it.
    ``inputs`` are the condition inputs no agent stands for (:func:`bind`).
    """
    model, emissions, agents, added = _emit(built, entities, library)
    _refuse_ruleless(built, emissions, library, model)
    _refuse_unchanging(built, emissions, model)
    _refuse_dropped(built, emissions, library, model)
    # Bound once every row has minted its own: bound as each row was built, a row sharing a LATER
    # row's `back_k` made it a new shared id, and that row's own `back_k` then clashed with it.
    merged: dict[str, object] = {}
    return model, [
        replace(bind(model, e, b.parameters, merged, set(entities or {}), inputs)
                if b.parameters else e, sites_added={
            name: {site: list(agents.agents[name].site_states.get(site, [])) for site in sites}
            for name, sites in names.items() if sites
        })
        for e, b, names in zip(emissions, built, added)
    ]


def _emit(
    built: list[Binding], entities, library
) -> tuple[pysb.Model, list[Emission], BaseAgentSet, list[dict[str, list[str]]]]:
    """The bindings ``built`` into one model before any is refused or bound: the model, each one's
    emission, the monomer pass's agents and the sites each one's scheme added."""
    stmts = [stmt for b in built for stmt in b.over]
    # INDRA's monomer pass collects every site its own statement types imply; it skips the
    # vocabulary in :mod:`statements`, whose agents carry only the sites their own conditions
    # name, so those are added directly. A chain reads a control row as an input, the state it
    # makes left off every agent (:func:`_coarse_grained`), so that row gives no site, but where
    # the scheme itself turns it.
    read = {id(s) for b in built if len(b.over) > 1
            for joint in [getattr(library.get(entry_key(b.over, b.policy)), "joint", None)]
            for s in b.over if isinstance(s, _CONTROL) for name, (_, site), _ in [_turn(s)]
            if not joint or (name, site) not in joint.turned(b.over)}
    indra = PysbAssembler([stmt for stmt in stmts if id(stmt) not in read])
    indra.processed_policies = {
        stmt.uuid: IndraPolicy(_monomer_policy(b.policy, library)) for b in built for stmt in b.over
    }
    indra.agent_set = agents = BaseAgentSet()
    indra._monomers()
    for stmt in stmts:
        for agent in stmt.real_agent_list():
            agents.get_create_base_agent(agent)
    # Where the rows place each molecule: a seed or a readout elsewhere moves none it makes new.
    placed = {name: set(base.site_states.get("loc", ())) for name, base in agents.agents.items()}
    for agent in (entities or {}).values():
        agents.get_create_base_agent(agent)
    # INDRA's pass gives a substrate its modification site only through an enzyme; an
    # enzyme-less modification (`basal`) would otherwise name a site its monomer lacks.
    for stmt in stmts:
        if isinstance(stmt, Modification) and stmt.sub is not None:
            agents.get_create_base_agent(stmt.sub).create_mod_site(stmt._get_mod_condition())
    # A scheme entry (:mod:`schemes`) names sites INDRA's pass does not give: its bonds, a
    # molecule the statement does not mention. Its states are checked against the sites the
    # molecule has without any scheme's.
    given = {
        name: (list(base.sites), {s: list(v) for s, v in base.site_states.items()})
        for name, base in agents.agents.items()
    }
    added: list[dict[str, list[str]]] = []
    for b in built:
        entry = library.get(entry_key(b.claim, b.policy))
        before = {name: set(base.sites) for name, base in agents.agents.items()}
        for agent, site, site_states in getattr(entry, "scheme_sites", lambda *_: ())(
                b.claim, given, b.key):
            base = agents.get_create_base_agent(agent)
            if site is not None:
                base.create_site(site, site_states)
        added.append({
            name: [s for s in base.sites if s not in before.get(name, ())]
            for name, base in agents.agents.items()
        })

    left = {_n(n): at for n, at in _left_from(stmts).items()}
    for name, base in agents.agents.items():
        if at := base.site_states.get("loc"):
            own = placed.get(name, set())
            first = lambda loc: (  # noqa: E731,B023
                loc != "cytoplasm", loc not in left.get(name, ()), loc)
            base.site_states["loc"] = (sorted(set(at) & own, key=first)
                                       + sorted(set(at) - own, key=first))
    model = pysb.Model(name="statements", _export=False)
    for base in agents.agents.values():
        monomer = pysb.Monomer(base.name, base.sites, base.site_states, _export=False)
        model.add_component(monomer)
        for db_name, db_ref in base.db_refs.items():
            annotation = get_annotation(monomer, db_name, db_ref)
            if annotation is not None:
                model.add_annotation(annotation)
    emissions: list[Emission] = []
    for b in built:
        try:
            emissions.append(instantiate(b.claim, model, b.policy, b.key, library))
        except ComponentDuplicateNameError as exc:
            raise MechanismError(
                f"{'binding' if JOIN in b.key else 'row'} {b.key!r} names a parameter or rule as "
                f"another row or binding names its own ({str(exc).split(': ')[-1]}: "
                "`<prefix>_<name>`, joined prefixes by `_`): rename one of the rows"
            ) from exc
    return model, _with_copies(model, emissions), agents, added


def _with_copies(model: pysb.Model, emissions: list[Emission]) -> list[Emission]:
    """``emissions``, each rule of ``model`` degrading a receptor and letting its partners go
    written twice where a rule binds it to a copy of a ligand it leaves free (`nondepleting`):
    free of that ligand, and bound to the copy, which goes with the receptor instead of joining
    the free ligand."""
    of: dict[str, str] = {}  # each second rule: the one it was written from
    for receptor, mine, ligand, theirs in [c for rule in model.rules for c in _copies(rule)]:
        for rule in [r for r in model.rules if r.delete_molecules]:
            taken, made = (side.complex_patterns for side in (
                rule.reactant_pattern, rule.product_pattern))
            k, n = next(((k, n) for k, cp in enumerate(taken) if cp is not None
                         for n, mp in enumerate(cp.monomer_patterns)
                         if mp.monomer is receptor.monomer), (None, None))
            if k is None or any(mp.monomer is receptor.monomer for cp in made if cp is not None
                                for mp in cp.monomer_patterns):
                continue
            cp, states = taken[k], taken[k].monomer_patterns[n].site_conditions
            if isinstance(states.get(mine), int):  # the copy, written out: let go no more
                rule.product_pattern = ReactionPattern([x for x in made if x is None or not any(
                    mp.monomer is ligand.monomer for mp in x.monomer_patterns)])
            if states.get(mine, ANY) is not ANY:
                continue

            def holding(bond: int | None) -> ReactionPattern:
                mps = [*cp.monomer_patterns, *([ligand.monomer(**{theirs: bond})] if bond else [])]
                mps[n] = receptor.monomer(**states | {mine: bond})
                return ReactionPattern(
                    [*taken[:k], pysb.ComplexPattern(mps, cp.compartment), *taken[k + 1:]])

            bound = holding(1 + sum(len(mp.site_conditions) for mp in cp.monomer_patterns))
            if mine in states:
                rule.reactant_pattern = bound
                continue
            twin = pysb.Rule(f"{rule.name}_{ligand.monomer.name}", RuleExpression(
                bound, rule.product_pattern, False), rule.rate_forward, delete_molecules=True,
                _export=False)
            rule.reactant_pattern = holding(None)
            _add(model, twin)
            of[twin.name] = of.get(rule.name, rule.name)
    return [replace(e, rules=(*e.rules, *(t for t, r in of.items() if r in e.rules)))
            for e in emissions]


def _copies(rule: pysb.Rule) -> Iterator[tuple]:
    """Each molecule ``rule`` binds to a copy it makes of another it takes and leaves:
    ``(molecule, its site, copy, its site)``."""
    taken, made = ([mp for cp in side.complex_patterns if cp is not None
                    for mp in cp.monomer_patterns]
                   for side in (rule.reactant_pattern, rule.product_pattern))
    had, has = (Counter(mp.monomer.name for mp in mps) for mps in (taken, made))
    for a, b in permutations(made, 2):
        for site, bond in a.site_conditions.items():
            at = next((s for s, v in b.site_conditions.items() if isinstance(v, int) and v == bond
                       ), None) if isinstance(bond, int) else None
            if at and has[b.monomer.name] > had[b.monomer.name] > 0 and (
                    has[a.monomer.name] == had[a.monomer.name]):
                yield a, site, b, at


#: The statements that change an activity alone, their object written without it.
_CONTROL = (RegulateActivity, Gef, Gap)

#: What to do where a row does nothing for the reaction it is joined to.
_ONE_FORM = ("write what one row makes and another takes or acts by in one form, every state of it "
             "and partner (`C{activity:on}` or `C{~D}`, not `C`), or bind them apart")


def _turns(stmt: Statement) -> dict[str, dict]:
    """The states ``stmt`` turns, by agent (none it leaves as it was): each to the value it turns
    it to."""
    from .statements import taken_and_made

    if isinstance(stmt, Complex):  # `P{pS1} binds P` makes neither the other's state
        return {}
    taken, given = taken_and_made(stmt)
    return {a.name: {k: _facets(a).get(k) for k in keys} for a, e in given if e > 0
            for b in taken if b.name == a.name and (keys := _changed(b, a))}


def _turn(stmt: Statement) -> tuple[str, tuple, object]:
    """The one state a control row (:data:`_CONTROL`) turns: its object's name, the state, and the
    value it turns it to (:func:`_turns`)."""
    ((name, turned),) = _turns(stmt).items()
    ((key, value),) = turned.items()
    return name, key, value


def _compatible(x: Agent, y: Agent, moved: set[tuple]) -> bool:
    """Whether ``x`` and ``y`` may be one form: no state both write differs, nor a partner one has
    bound the other has free (:func:`_states`), but for ``moved``."""
    fx, fy = _states(x), _states(y)
    return all(fx[k] == fy[k] for k in (fx.keys() & fy.keys()) - moved)


def _start_locations(over: tuple[Statement, ...]) -> dict[str, str]:
    """Where each molecule of a chain ``over`` starts, as :func:`default_state` places it: in the
    cytoplasm where its rows name that location, else where a move takes it from and none to
    (:func:`_left_from`), else in the first they name by name."""
    named: dict[str, set] = {}
    for stmt in over:
        for agent in named_agents(stmt):
            named.setdefault(agent.name, set()).update({agent.location} - {None})
        if isinstance(stmt, Translocation):
            named[stmt.agent.name] |= {stmt.from_location or "cytoplasm", stmt.to_location} - {None}
    left = _left_from(over)
    return {n: "cytoplasm" if "cytoplasm" in at else min(
        at, key=lambda loc: (loc not in left.get(n, ()), loc))  # noqa: B023
        for n, at in named.items() if at}


def _left_from(stmts) -> dict[str, set[str]]:
    """Each molecule's locations a move of ``stmts`` takes it from and none moves it to: where it
    starts, where its rows place it elsewhere than the cytoplasm."""
    moves = [s for s in stmts if isinstance(s, Translocation)]
    return {n: {s.from_location or "cytoplasm" for s in moves if s.agent.name == n} - {
        s.to_location for s in moves if s.agent.name == n} for n in {s.agent.name for s in moves}}


def _coarse_grained(
    over: tuple[Statement, ...], prefix: str, model: pysb.Model, joint: Joint
) -> tuple[list[tuple[Agent, list[str], Effect]], Composed, set[str], set[int],
           dict[int, set[int]], tuple[list[list[Agent]], set[int]], Network, tuple[list, list]]:
    """The rows ``over`` of joint binding ``prefix`` under its scheme ``joint``: those whose
    reactions the scheme's adds up its steps (:meth:`influence.Reactions.add_up`), the rest driving
    it, a row changing a catalyst folded away with it (MEK of RAF -> MEK -> ERK). Returns the
    drivers, ``(agent, rows, effect)``, each with the rows it drives the reaction by and what more
    of it does to that (:meth:`influence.Network.sign`); the scheme's reaction; the
    molecules folded away (:func:`_folded`); the steps; the ways back
    (:meth:`influence.Reactions.ways_back`); what each row acts by (:func:`_acts`); the
    rows' network; and the reaction's two sides. Refused: a conversion half written
    (:func:`_refuse_half_written`), a molecule made where the chain does not place it
    (:func:`_refuse_placed_apart`), a site written on one side only (:func:`_refuse_unpaired`), a
    row no path leads from, and a scheme that is no sum of their reactions."""
    from .constraints import _subjects
    from .schemes import _agents

    rows = prefix.split(JOIN)
    _refuse_half_written(over, rows)
    _refuse_placed_apart(over, rows, model)
    its = reactions(over, rows)  # refusing a row that builds nothing, by name

    def scheme(m: pysb.Model) -> str:
        """Add the scheme's rule to ``m``, its rows' own network."""
        left, right = joint_sides(over, m, joint)
        # A molecule it makes new, its activity unwritten, is as the rows make it.
        def more(r: pysb.Rule, name: str, **written) -> bool:
            """Whether ``r`` makes more of ``name``, so ``written``, than it takes."""
            took, made = (
                sum(x.monomer.name == name and written.items() <= x.site_conditions.items()
                    for cp in side.complex_patterns if cp is not None for x in cp.monomer_patterns)
                for side in (r.reactant_pattern, r.product_pattern))
            return made > took

        for mp, said in ((x, y) for cp, of in zip(right, joint_sides(over, m, joint, full=False)[1])
                         for x, y in zip(cp.monomer_patterns, of.monomer_patterns)):
            mp.site_conditions |= {
                site: "active" for site in mp.site_conditions.keys() - said.site_conditions.keys()
                if any(more(r, mp.monomer.name) and more(r, mp.monomer.name, **{site: "active"})
                       for r in m.rules)}
        k = pysb.Parameter("scheme__k", 1.0, _export=False)
        rule = pysb.Rule("scheme__", RuleExpression(
            ReactionPattern(left), ReactionPattern(right), False), k,
            delete_molecules=joint.line.delete_molecules, _export=False)
        _add(m, k, rule)
        return rule.name

    sides = joint_sides(over, model, joint)
    _refuse_unpaired(prefix, joint.line.text, *sides)
    # What the scheme leaves unwritten of a molecule it makes new is no claim.
    asked = joint_sides(over, model, joint, full=False)
    composed = _composed(over, *asked)
    summed = Reactions(over, rows, scheme)
    if summed.large:
        summed.refuse_large()
    steps, through, round_ = summed.add_up(
        joint.line.text, over, rows, composed.takes, asked)
    back = {} if its.large else its.ways_back(its.taken(composed.takes), steps)
    net = network(over, rows, composed, frozenset(steps | through))
    kept = {i for a in round_ for i in net.forms(a)}
    # A step turns with the reaction, whatever paths of the rows built alone say (b of `K binds S`,
    # `K{!S} -> K{~S} + S{pS1, ~K}`, its bond turned back); a way back with no subject is the
    # constant's (`FS -> F + S{-pS1}` of `F + S{pS1} -> FS` beside `K phosphorylates S at S1`).
    ends = {_n(x.name) for x in _molecules([*composed.takes, *(x for x, _ in composed.makes)])}
    for name, _, up, down in [] if net.large else net.supply(ends):
        _refuse_half_made(over, rows, up, name)
        # A row that never runs (`VHL decreases HIF1A{pP564}`, which none forms) removes nothing.
        if up and down or {*range(len(rows))} - net.leads - steps - {*(
                net.flow.row % net.n).tolist()}:
            continue
        raise MechanismError(
            f"binding {prefix!r}: rows {[rows[i] for i in up or down]} "
            + (f"make {name}, and none removes it: join the row that does (`{name} is degraded`)"
               if up else f"remove {name}, and none makes it: join the row that does, in the "
               f"state it is made in (`{name}{{...}} is produced`)")
            + f", leaving {name} out of the rate, or bind them apart")
    if lost := [rows[i] for i in sorted(net.loses)]:
        raise MechanismError(
            f"binding {prefix!r}: rows {lost} only use one thing up, by nothing that a rate could "
            "read: write what does it (`F decreases S`), or bind them apart")
    if loose := [p for i, p in enumerate(rows) if i not in net.leads | steps]:
        raise MechanismError(
            f"binding {prefix!r}: each of its rows is a step of its scheme's reaction, "
            f"`{joint.line.text}`, or drives it, but no path leads from {loose} to what that "
            "makes: each row built alone, no rule of theirs leaves what a rule on the way to it "
            "reads, but by undoing it or making part of it: " + _ONE_FORM)
    folded = _folded(over, back, composed, kept, net)

    # What drives the reaction, each by the rows it acts in as they write it, else under its name,
    # and those beside the steps naming it alike, else by any; what the reaction holds, only by
    # those it acts in.
    has, uses = ({(x.name, i) for x in _molecules(xs) for i in net.holds(x) - but} for xs, but in (
        ([*composed.takes, *(x for x, _ in composed.makes)], set()), (composed.takes, kept)))
    used = {i for x in composed.takes for i in net.forms(x)} - kept
    (acts, constant), drivers = _acts(over, net, back, steps, through, composed.takes), []
    agents = _agents(over)
    read = [agents[name] for name in sorted(
        s.name for s in parse_rate(joint.runs).free_symbols if s.name in agents)]
    for form, x in {name_key(a): a for s in over for a in named_agents(s)}.items():
        of = net.forms(x)
        inside = not has.isdisjoint(mine := {(x.name, i) for i in of})
        on = {j for j in net.takes_part(x) if j not in steps or of & kept or any(
            c.name == x.name for c in _subjects(over[j])) or not inside}
        its = [(j, y) for j in on for y in acts[j] if y.name == x.name]
        by = {j for j, y in its if name_key(y) == form} or {
            j for j, y in its if not inside or net.fed(y, j)}
        alike = {j for j in on - steps if not (inside and net.making(used, j)) and any(
            name_key(a) == form for a in named_agents(over[j]))}
        # A way back is one of these only for what the reaction makes, and by no other row.
        if ways := by | alike - {*back} or (
                on if not inside else set() if of & used else alike):
            drivers.append((x, [rows[j] for j in sorted(ways)], net.sign(
                x, None if has.isdisjoint(mine) else ways, read)))
    return drivers, composed, folded, steps, back, (acts, constant), net, sides


def _acts(over: tuple[Statement, ...], net: Network, back: dict[int, set[int]], steps: set[int],
          through: set[int], takes: list[Agent]) -> tuple[list[list[Agent]], set[int]]:
    """What each row of a chain acts by: its subject; else, of what it takes, what no other row
    makes (a way ``back`` makes nothing anew for those it turns back, nor, acting by nothing, for
    others), and, where any is left, neither, beside the ``steps``, the reaction takes (``takes``)
    nor acts in another row (R of `L binds R`, `R{~L} phosphorylates S`). And the rows the constant
    stands for, where they act by nothing else: those turning, or only turned, back, another way
    ``through``, and one binding only what the reaction takes to each other."""
    from .constraints import _subjects
    from .statements import taken_and_made

    out, gone = [_subjects(s) for s in over], {i for t in takes for i in net.forms(t)}
    acting = {i for of in out for a in of for i in net.forms(a)}
    constant = {*back, *through}.union(
        *(of for k, of in back.items() if not {k, *of} & steps),
        {k for k, s in enumerate(over) if isinstance(s, Complex) and all(
            net.forms(t) & gone for t in taken_and_made(s)[0])})
    for k in [k for k, of in enumerate(out) if not of]:
        s, idle = over[k], net.sources | {
            j for j, of in back.items() if k not in back and k in of}
        every = [(a, t) for a, t in zip(s.obj_from if isinstance(s, Conversion) else
                                        s.real_agent_list(), taken_and_made(s)[0])]
        own = [(a, t) for a, t in every if not net.fed(t, k, idle)]
        handed = len(own) < len(every)
        own = [x for x in own if k in steps or not net.forms(x[1]) & (
            gone | net.handed if k in back else gone)] or (
            [] if k in constant or handed else own)
        out[k] = [a for a, t in own if not net.forms(t) & acting] or [
            a for a, _ in own if not handed]
    for k in (k for k, s in enumerate(over) if net.enzyme[k] and not _subjects(s)):
        out[k] = [*{name_key(a): a for a in [*out[k], *(
            a for j in sorted(net.round[k]) for a in taken_and_made(over[j])[0]
            if net.forms(a) & net.enzyme[k])]}.values()]
    return out, constant


def _bare(agent: Agent, **state) -> Agent:
    """``agent`` in no state but ``state``, bound to nothing: its name and its identifiers, which
    INDRA names a binding site after."""
    return Agent(agent.name, db_refs=agent.db_refs, **state)


def _facets(agent: Agent) -> dict[tuple, object]:
    """The states ``agent`` is written in, each by what it is a state of: a modification by its
    type and site, a mutation by its site, an activity by its type, the location."""
    out: dict[tuple, object] = {
        ("mod", m.mod_type, m.residue, m.position): m.is_modified for m in agent.mods
    } | {("mut", m.position, m.residue_from): m.residue_to for m in agent.mutations}
    if agent.activity is not None:
        out[("activity", agent.activity.activity_type)] = agent.activity.is_active
    if agent.location:
        out[("location",)] = agent.location
    return out


def _changed(before: Agent, after: Agent) -> set[tuple]:
    """The states a step changes, from ``before`` to ``after`` (:func:`_facets`)."""
    a, b = _facets(before), _facets(after)
    return {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}


def _with_facets(agent: Agent, source: Agent, keys: set[tuple]) -> Agent:
    """``agent`` in the states ``source`` is written in for ``keys``, unwritten where it has none."""
    out, given = deepcopy(agent), _facets(source)
    for key in sorted(keys, key=repr):
        if key[0] == "mod":
            out.mods = [m for m in out.mods if (m.mod_type, m.residue, m.position) != key[1:]]
            if key in given:
                out.mods.append(ModCondition(*key[1:], given[key]))
        elif key[0] == "activity":
            out.activity = ActivityCondition(key[1], given[key]) if key in given else None
        elif key[0] == "location":
            out.location = given.get(key)
        elif key[0] == "mut":
            out.mutations = [m for m in out.mutations if (m.position, m.residue_from) != key[1:]]
            if key in given:
                out.mutations.append(MutCondition(key[1], key[2], given[key]))
    return out


def _refuse_placed_apart(over: tuple[Statement, ...], rows: list[str], model: pysb.Model) -> None:
    """Refuse a chain making a molecule new, its location unwritten, where the model starts it
    elsewhere than the chain's rows place it (:func:`_start_locations`; `S -> P by K` beside `J
    increases P{@nucleus}` makes P in the cytoplasm another row names): a chain is traced where its
    rows place it."""
    from .statements import taken_and_made

    starts = _start_locations(over)
    for row, stmt in zip(rows, over):
        taken, given = taken_and_made(stmt)
        for a, _ in given:
            if (at := starts.get(a.name)) and a.location is None and not any(
                    t.name == a.name for t in taken) and (
                    loc := default_state(model.monomers[_n(a.name)]).get("loc")) != _n(at):
                raise MechanismError(
                    f"binding {JOIN.join(rows)!r}: row {row!r} makes {a.name} with its location "
                    f"unwritten, so in the {loc}, where a row outside the chain places it, while "
                    f"the chain's rows place it in the {at}: write its location in row {row!r}"
                )


def _half_written(stmt: Statement) -> tuple[Agent, Agent, set] | None:
    """A molecule a conversion or a transition takes and makes under one name, the product leaving
    unwritten a state or partner the taken one writes (`S{pS1} -> S{pT2}`): taken, made and what
    is left out."""
    from .statements import taken_and_made

    def partners(a: Agent) -> set[tuple]:
        return {("bond", bc.agent.name) for bc in a.bound_conditions}

    taken, given = taken_and_made(stmt)
    # A partner it makes too it lets go of (`A{!B} -> A + B`).
    freed = {("bond", m.name) for m, e in given if e > 0}
    made = [m for m, e in given if e > 0]
    for t in taken:  # one it gives back as it took it is no other's product
        if (same := next((m for m in made if name_key(m) == name_key(t)), None)) is not None:
            taken, made = [x for x in taken if x is not t], [x for x in made if x is not same]
    for t in taken:
        for m in made:
            if t.name == m.name and (left := (set(_facets(t)) - set(_facets(m)))
                                     | (partners(t) - partners(m) - freed)):
                return t, m, left
    return None


def _refuse_half_written(over: tuple[Statement, ...], rows: list[str]) -> None:
    """Refuse a conversion of one molecule into itself whose product leaves unwritten what the
    taken form writes (:func:`_half_written`), a state or a partner bound or free: a conversion
    makes its product new, which a rule cannot carry over half written, and a chain cannot read
    both ways."""
    for row, stmt in zip(rows, over):
        if half := _half_written(stmt):
            taken, made, left = half
            states = {k for k in left if k[0] != "bond"}
            bonds = [bc for bc in taken.bound_conditions if ("bond", bc.agent.name) in left]
            kept = _with_facets(made, taken, states)
            kept.bound_conditions = [*made.bound_conditions, *deepcopy(bonds)]
            # Kept as they were, they would leave the row changing nothing: say them made new.
            fresh = _facets(kept) == _facets(taken) and not any(
                bc.is_bound for bc in made.bound_conditions)
            if fresh:
                kept = _with_facets(_started(made, states, {
                    k: v for k, v in _facets(taken).items() if k[0] == "location"}), taken,
                    {k for k in states if k[0] == "mut"})
                kept.bound_conditions = [*made.bound_conditions, *(
                    BoundCondition(_bare(bc.agent), False) for bc in bonds)]
                if _states(kept) == _states(taken):  # `GLC{@extracellular}` into `GLC`
                    raise MechanismError(
                        f"row {row!r} turns `{_agent_said(taken)}` into `{_agent_said(made)}`, "
                        "leaving unwritten where it makes it: a conversion makes its product new, "
                        "so write on the product the state or location it makes")
            raise MechanismError(
                f"row {row!r} turns `{_agent_said(taken)}` into `{_agent_said(made)}`, which "
                f"leaves unwritten {len(left)} state(s) or partner(s) the taken form writes: a "
                "conversion "
                "makes its product new, so write each of them on the product, in the state it is "
                f"made in (`{_agent_said(kept)}`"
                + (", made new)" if fresh else " where they stay as they were)")
            )


def _refuse_half_made(over: tuple[Statement, ...], rows: list[str], up: list[int], name: str
                      ) -> None:
    """Refuse a row, of those (``up``) making the molecule ``name`` new, that leaves unwritten a
    mark, an activity or the location another row writes: what drives the reaction hangs on it
    (`RAF1 is produced` beside `AKT1 inhibits RAF1`)."""
    from .statements import taken_and_made

    told: dict[tuple, set] = {}
    for s in over:
        taken, made = taken_and_made(s)
        for a in _molecules([*named_agents(s), *taken, *(m for m, _ in made)]):
            for key, value in _facets(a).items() if _n(a.name) == name else ():
                told.setdefault(key, set()).add(value)
    turned = {to for s in over for of, its in _turns(s).items() if _n(of) == name
              for to in its.items()}
    for i in up:
        taken, made = taken_and_made(over[i])
        for a in (a for a in _molecules([m for m, _ in made]) if _n(a.name) == name
                  and name not in {_n(t.name) for t in _molecules(taken)}):
            if left := {k for k in told.keys() - _facets(a).keys() if k[0] != "mut" and not (
                    k[0] == "activity" and a.activity)}:
                # Say, as what the rows turn it from.
                said = _agent_said(_started(a, left, {k: min(
                    {v for v in told[k] if (k, v) not in turned} or told[k], key=str)
                    for k in left}))
                raise MechanismError(
                    f"binding {JOIN.join(rows)!r}: row {rows[i]!r} makes {_agent_said(a)}, leaving "
                    f"unwritten {len(left)} state(s) other rows write, on which what they do to "
                    f"its reaction hangs: write the state it is made in (`{said}`, or another)")


def _forming(stmt: Statement) -> set[tuple]:
    """What ``stmt`` forms, each as ``(name, state, value)``: the states it turns a molecule to or
    makes it new in, the bonds it makes (not one it carries, as a move of ``M{!X}``)."""
    return {(m.name, k, v) for m, turned in _given(*_bound_both(stmt))
            for k, v in _states(m).items() if turned is None or k in turned}


def _driving(stmt: Statement) -> list[Agent]:
    """What ``stmt`` takes or is driven by: its subject, and a control row's object, as written."""
    from .constraints import _subject
    from .statements import taken_and_made

    return [*taken_and_made(stmt)[0], *([_object(stmt)] if isinstance(stmt, _CONTROL) else []),
            *([c] if (c := _subject(stmt)) is not None else [])]


def _started(agent: Agent, keys: set[tuple], new: dict[tuple, object]) -> Agent:
    """``agent`` with each state of ``keys`` as ``new`` has it, off or unmarked where not."""
    out = _with_facets(agent, Agent(agent.name), keys)
    for key in sorted(keys, key=repr):
        if key[0] == "mod":
            out.mods.append(ModCondition(*key[1:], new.get(key, False)))
        elif key[0] == "activity":
            out.activity = ActivityCondition(key[1], new.get(key, False))
        elif key[0] == "location":
            out.location = new.get(key)
    return out


def _in_common(a: Agent, b: Agent) -> Agent:
    """``a`` in the states and bonds ``b`` writes too."""
    if name_key(a) == name_key(b):
        return a
    return _written_in(a, {k for k, v in _states(a).items() if _states(b).get(k) == v})


def _written_in(a: Agent, keys: set[tuple]) -> Agent:
    """``a`` in its states and bonds of ``keys`` alone."""
    out = _with_facets(_bare(a), a, {k for k in keys if k[0] != "bond"})
    out.bound_conditions = [
        bc for bc in a.bound_conditions if ("bond", _n(bc.agent.name)) in keys]
    return out


def _states(agent: Agent) -> dict[tuple, object]:
    """The states ``agent`` is written in (:func:`_facets`), its partners too."""
    return _facets(agent) | {("bond", _n(b.agent.name)): b.is_bound
                             for b in agent.bound_conditions}


def _bound_to(a: Agent, name: str) -> bool:
    return any(c.is_bound and c.agent.name == name for c in a.bound_conditions)


def _bound_both(stmt: Statement) -> tuple[list[Agent], list[tuple[Agent, int]]]:
    """What ``stmt`` takes and makes (:func:`statements.taken_and_made`), a binding's partners
    each taken free of the others and made bound to them. A row taking a molecule written bound,
    not making it back bound, takes its partners with it, as the complex its rule matches: one it
    writes among its products is let go (B of `A{!B} -> X + B`), the others used up (S of
    `E{!S} -> E{~S} + P`); either made, its bond to the other unwritten, is made free of it (R of
    `R{!L, pY1} -> R{pY1} + L`), as INDRA writes a product; a bond it makes new makes the partner
    too, in the states taken (B of `A{~B} + B -> A{!B}`, the other R of `R{~R} + R{~R} ->
    R{!R}`)."""
    from .statements import taken_and_made

    if not isinstance(stmt, Complex):
        taken, made = taken_and_made(stmt)
        taken, made = [deepcopy(t) for t in taken], [(deepcopy(m), e) for m, e in made]
        if isinstance(stmt, DecreaseAmount) and (held := [
                b.agent for b in stmt.obj.bound_conditions if b.is_bound]):
            made = [(deepcopy(a), 1) for a in held]  # let go
        partners = []
        for t in taken:
            back = next((m for m, e in made if e > 0 and m.name == t.name), None)
            for b in (b for b in t.bound_conditions if b.is_bound):
                if back is not None and _bound_to(back, b.agent.name):
                    continue
                partner = deepcopy(b.agent)
                partner.bound_conditions = [BoundCondition(_bare(t))]
                partners.append(partner)
                for m, e in made:
                    other = {t.name: b.agent, b.agent.name: t}.get(m.name)
                    if e > 0 and other and not any(c.agent.name == other.name
                                                   for c in m.bound_conditions):
                        m.bound_conditions.append(BoundCondition(_bare(other), False))
        taken += partners
        # A bond it makes new makes the partner bound too, as INDRA writes the product complex,
        # from one it takes free of it.
        for m, e in [x for x in made if x[1] > 0]:
            for b in (b for b in m.bound_conditions if b.is_bound):
                if not any(t.name == m.name and _bound_to(t, b.agent.name) for t in taken) and \
                        not any(x is not m and x.name == b.agent.name and _bound_to(x, m.name)
                                for x, _ in made):
                    partner, freed = deepcopy(b.agent), []
                    if was := [t for t in taken if t.name == b.agent.name][b.agent.name == m.name:]:
                        partner = _with_facets(
                            partner, was[0], set(_facets(was[0])) - set(_facets(partner)))
                        freed = [BoundCondition(_bare(c.agent), False)
                                 for c in was[0].bound_conditions if c.is_bound]
                    partner.bound_conditions = [BoundCondition(_bare(m)), *freed]
                    made.append((partner, 1))
                    for x, y in ((b.agent, m), (m, b.agent)):
                        for t in (t for t in taken if t.name == x.name and not any(
                                c.agent.name == y.name for c in t.bound_conditions)):
                            t.bound_conditions.append(BoundCondition(_bare(y), False))
        return taken, made
    taken: list[Agent] = []
    made: list[tuple[Agent, int]] = []
    for m in stmt.members:
        others = {o.name: _bare(o) for o in stmt.members if o is not m}
        for bound in (False, True):
            x = deepcopy(m)
            x.bound_conditions = [b for b in x.bound_conditions if b.agent.name not in others] + [
                BoundCondition(others[o], bound) for o in sorted(others)]
            if bound:
                made.append((x, 1))
            else:
                taken.append(x)
    return taken, made


def _one(x: Agent, y: Agent) -> bool:
    """Whether ``x`` and ``y`` may be one form of one molecule."""
    return x.name == y.name and _compatible(x, y, set())


def _given(taken: list[Agent], made: list[tuple[Agent, int]]
           ) -> list[tuple[Agent, set[tuple] | None]]:
    """What is made from ``taken`` (:func:`_bound_both`), each with the states it is turned to
    (:func:`_states`) from each form taken; None for a molecule made new, more of it than taken."""
    made, out = [m for m, e in made if e > 0], []
    for m in made:
        before = [_states(t) for t in taken if t.name == m.name]
        new, now = len(before) < sum(x.name == m.name for x in made), _states(m)
        out += [(m, None)] if new else [
            (m, {k for k in was.keys() | now.keys() if was.get(k) != now.get(k)})
            for was in before]
    return out


def _feeds(given: list[tuple[Agent, set[tuple] | None]], y: Agent) -> bool:
    """Whether what a row gives (:func:`_given`) is ``y`` as another names it: made new, or turned
    to a state ``y`` is written in. Every feed of one row of a chain into another is this one."""
    return any(_one(m, y) and (c is None or bool(c & _states(y).keys())) for m, c in given)


def _molecules(side: list[Agent]) -> list[Agent]:
    """Each molecule of ``side``, bound to the partners it is written bound to, by name."""
    out = []

    def visit(a: Agent, partner: Agent | None) -> None:
        x = deepcopy(a)
        x.bound_conditions = [BoundCondition(_bare(b.agent), b.is_bound)
                              for b in a.bound_conditions] + (
            [BoundCondition(_bare(partner))] if partner else [])
        out.append(x)
        for b in a.bound_conditions:
            if b.is_bound:
                visit(b.agent, a)
    for a in side:
        visit(a, None)
    return out


def _folded(over: tuple[Statement, ...], back: Iterable[int], composed: Composed,
            kept: set[int], net: Network) -> set[str]:
    """The molecules the rows ``over`` make new that their reaction (``composed``) does not hold,
    by the name of their monomer: of a way back (``back``), none it gives another row back; nor
    what goes round (``kept``) but joined of what does (ES of `E + S -> ES`)."""
    from .statements import taken_and_made

    out = set()
    led = {t.name for i, s in enumerate(over) if i not in back for t in taken_and_made(s)[0]}
    for i, stmt in enumerate(over):
        if isinstance(stmt, _CONTROL):
            continue
        taken, given = _bound_both(stmt)
        made = [a for a, e in given if e > 0]
        new = {a.name for a in made if len(taken) > len(made) or not net.forms(a) & kept}
        out |= new - {t.name for t in taken} - (led if i in back else set())
    return {_n(name) for name in out - {a.name for a in _molecules(composed.real_agent_list())}}


def _as_agents(over: tuple[Statement, ...], cps: list[pysb.ComplexPattern]) -> list[Agent]:
    """The complexes ``cps`` as agents, each from its molecule in the most states, bound to the
    others, in the states and bonds the rows ``over`` write its molecules in."""
    named, states, bonds = {}, {}, {}
    for a in (a for s in over for a in [*named_agents(s), *(
            [Agent(s.agent.name, db_refs=s.agent.db_refs, location=s.from_location or "cytoplasm")]
            if isinstance(s, Translocation) else [])]):
        named[_n(a.name)] = _bare(a)
        for key, value in [*_facets(a).items(), *(
                ((k, v) for s in over for k, v in _turns(s).get(a.name, {}).items()))]:
            for v in (True, False) if isinstance(value, bool) else [value] * (value is not None):
                (site, at), = _plain(get_site_pattern(
                    _started(Agent(a.name), {key}, {key: v}) if key[0] != "mut" else Agent(
                        a.name, mutations=[MutCondition(key[1], key[2], v)]))).items()
                states[_n(a.name), site, at] = key, v
    for s in over:
        taken, made = _bound_both(s)
        for a, b in ((a, b.agent) for a in _molecules([*named_agents(s), *taken, *(
                x for x, _ in made)]) for b in a.bound_conditions):
            for x, y in ((a, b), (b, a)):
                bonds.setdefault((_n(x.name), get_binding_site_name(y)), {})[y.name] = _bare(y)
    out = []
    for cp in cps:
        mps, ends = cp.monomer_patterns, {}
        agents = [deepcopy(named.get(mp.monomer.name) or Agent(mp.monomer.name)) for mp in mps]
        for i, mp in enumerate(mps):
            for site, value in mp.site_conditions.items():
                state, bond = value if isinstance(value, tuple) else (
                    value, None) if isinstance(value, str) else (None, value)
                if (got := states.get((mp.monomer.name, site, state))) is not None:
                    agents[i] = _started(agents[i], {got[0]}, dict([got])) if (
                        got[0][0] != "mut") else _with_facets(agents[i], Agent("x", mutations=[
                            MutCondition(got[0][1], got[0][2], got[1])]), {got[0]})
                if isinstance(bond, int):
                    ends.setdefault(bond, []).append(i)
                elif (ys := bonds.get((mp.monomer.name, site))) and state is None:
                    agents[i].bound_conditions += [
                        BoundCondition(deepcopy(y), bond is not None)
                        for y in [*ys.values()][-1 if bond is not None else 0:]]
        todo = [max(range(len(mps)), key=lambda i: len(_states(agents[i])))]  # noqa: B023
        out.append(agents[todo[0]])
        done = {*todo}
        while todo:
            i = todo.pop(0)
            for j in (j for of in ends.values() if i in of for j in of if j not in done):
                agents[i].bound_conditions.append(BoundCondition(agents[j]))
                done.add(j)
                todo.append(j)
    return out


def _composed(over: tuple[Statement, ...], left: list, right: list) -> Composed:
    """The reaction ``left >> right`` of the rows ``over``, in their agents."""
    takes, makes = (sorted(_as_agents(over, side), key=lambda a: (a.name, repr(_states(a))))
                    for side in (left, right))
    # A removal makes nothing: what it takes away, as `statements._REACTIONS` writes one.
    return Composed(takes, [(a, 1) for a in makes] or [(a, -1) for a in takes])


def _said_reaction(over: tuple[Statement, ...], taken: list, made: list,
                   but: set[tuple[str, str]] | None = None) -> str:
    """A reaction of the rows ``over`` as their notation writes it, ``taken`` and ``made`` each
    ``(species, how many)``, in the states they are in but their start, or, given, the sites
    ``but``."""
    def left_open(cp: pysb.ComplexPattern) -> pysb.ComplexPattern:
        return pysb.ComplexPattern([mp.monomer({
            site: value for site, value in mp.site_conditions.items()
            if (mp.monomer.name, site) not in but or not isinstance(value, str)
        }) for mp in cp.monomer_patterns], cp.compartment) if but else cp

    def plainly(a: Agent) -> Agent:
        a.mods = [m for m in a.mods if m.is_modified]
        a.activity = a.activity if a.activity is not None and a.activity.is_active else None
        a.bound_conditions = [b for b in a.bound_conditions if b.is_bound]
        for b in a.bound_conditions:
            plainly(b.agent)
        return a

    return " -> ".join(" + ".join(
        (f"{n:.3g} " if abs(n - 1) > 1e-6 else "") + _agent_said(plainly(a) if but is None else a)
        for (_, n), a in zip(side, _as_agents(over, [left_open(x) for x, _ in side]))) or "nothing"
        for side in (taken, made))


def _refuse_unpaired(prefix: str, said: str, left: list, right: list) -> None:
    """Refuse a scheme writing a state or bond of a molecule on one side of its reaction only."""
    taken: dict[str, list[dict]] = {}
    for mp in (mp for cp in left for mp in cp.monomer_patterns):
        taken.setdefault(mp.monomer.name, []).append(mp.site_conditions)
    for mp in (mp for cp in right for mp in cp.monomer_patterns):
        if not (of := taken.get(mp.monomer.name)):
            continue
        was, now = of.pop(0), mp.site_conditions
        for only, other, side in ((now, was, "left"), (was, now, "right")):
            if new := sorted(only.keys() - other.keys()):
                start = default_state(mp.monomer) if side == "left" else other | only
                raise MechanismError(
                    f"binding {prefix!r}: its scheme's reaction, `{said}`, writes "
                    f"{', '.join(new)} of {mp.monomer.name} on one side only: write "
                    f"`{', '.join(f'{s}={start.get(s)!r}' for s in new)}`, or the state it is in "
                    f"there, on its {side} too")


def _monomer_policy(policy: str, library: dict[tuple[str, str], Policy]) -> str:
    """The INDRA policy whose monomer pass a row needs: its entry's; ``default`` for the entries of
    this module and the written ones."""
    entries = [fn for (_, p), fn in library.items() if p == policy]
    return getattr(entries[0], "indra_policy", "default") if entries else "default"


def _refuse_ruleless(
    built: list[Binding], emissions: list[Emission], library, model: pysb.Model
) -> None:
    """Refuse a row whose entry built no rule: the model would not contain what it asserts, and a
    constant it minted would be fitted to nothing. INDRA builds a rule once, so the same statement
    in a second row built nothing beside an orphan ``kf``, and it builds none for an ActiveForm.
    The same statement is the same by name (:func:`statements.name_key`), as INDRA names its rules:
    one agent grounded in one row and not in the other was told to take a policy that builds one.
    Any other is told the rows that build its rules' names already, where alone it builds them,
    and which other entries of ``library`` build its statement (:func:`_holding`). So is a row that
    built only some of them, met by a constant it minted that no rate reads: INDRA names a
    dissociation by its agents alone, so ``A binds B{pS1}`` beside ``A binds B`` built no
    ``A_B_dissociate``, and its ``kr`` was fitted to nothing."""
    rates = [r for rule in model.rules for r in (rule.rate_forward, rule.rate_reverse)]
    read = {
        s.name
        for r in rates
        if r is not None
        for s in (r.expand_expr() if isinstance(r, pysb.Expression) else r).free_symbols
    }
    single = [(b, e) for b, e in zip(built, emissions) if not e.joint]
    for i, (b, emission) in enumerate(single):
        if emission.rules and read.issuperset(emission.parameters):
            continue
        stmt, policy, prefix = b.claim, b.policy, b.key
        key = name_key(_state_unwritten(stmt))
        twin = next((o.key for o, _ in single[:i]
                     if name_key(_state_unwritten(o.claim)) == key), None)
        if twin is not None and not emission.rules:
            raise MechanismError(
                f"row {prefix!r} asserts the statement of row {twin!r} again, and INDRA builds its "
                "rule once, so this row builds nothing: merge the two rows, or give one another "
                "policy"
            )
        taken = [r for r in alone(stmt, policy, prefix, library) if r not in emission.rules]
        clash = sorted({e.prefix for e in emissions if e is not emission and {*e.rules} & {*taken}})
        if emission.rules and not clash:
            continue
        stmt_type = type(stmt).__name__
        others = _holding(stmt, policy, library)
        instead = (
            f"{', '.join(others)} build one for it: bind one, or write a mechanism with "
            "`mechanisms`" if others else "No other library entry builds one in every state it "
            "writes: write one with `mechanisms`, a `scheme` of its own rules"
        )
        if clash:
            raise MechanismError(
                f"row {prefix!r}: {stmt_type} under {policy!r} builds {taken}, which rows {clash} "
                "build already: INDRA builds a rule of one name once, and names it by its agents' "
                "tags but not their `-` (`B{-pS10}` as `B{pS10}`), a dissociation by its agents "
                "alone (`A_B_dissociate`). " + instead
            )
        raise MechanismError(
            f"row {prefix!r}: {stmt_type} under {policy!r} builds no rule, so the model would "
            f"not contain it. {instead}"
        )


def _holding(stmt: Statement, policy: str, library) -> list[str]:
    """The entries of ``library`` other than ``policy`` that build a rule for ``stmt`` and hold
    every state it writes (:func:`_dropped`), each quoted for a refusal."""
    holding = []
    for key in sorted(library):
        if key[0] != type(stmt).__name__ or key[1] == policy:
            continue
        try:
            model, (emission,), *_ = _emit([Binding("r", (stmt,), key[1])], {}, library)
        except MechanismError:
            continue
        if emission.rules and not _dropped(stmt, library[key], emission, model):
            holding.append(f"`{key[1]}`")
    return holding


def _refuse_dropped(
    built: list[Binding], emissions: list[Emission], library, model: pysb.Model
) -> None:
    """Refuse a row that writes a state none of its rules holds, naming the state and the entries
    that hold it: ``E{!Q{pS9}} phosphorylates B`` under INDRA's policies built ``E(q=ANY)``, so E
    bound to any Q acted, without a word."""
    for b, emission in zip(built, emissions):
        if emission.joint:  # its molecules are its rows' own (:func:`schemes.joint_sides`)
            continue
        stmt, policy, prefix = b.claim, b.policy, b.key
        entry = library[type(stmt).__name__, policy]
        if not (dropped := _dropped(stmt, entry, emission, model)):
            continue
        others = _holding(stmt, policy, library)
        states = dict.fromkeys(f"`{_agent_said(state)}`" for state in dropped)
        patterns = dict.fromkeys(f"`{_complex(model, state)}`" for state in dropped)
        raise MechanismError(
            f"row {prefix!r}: {type(stmt).__name__} under {policy!r} builds no rule that holds "
            f"{', '.join(states)}, so the model would leave out what the row writes. "
            + (f"Every state it writes is held by {', '.join(others)}: bind one, or write"
               if others else "No other library entry holds every state it writes: write")
            + f" a mechanism with `mechanisms`, a `scheme` that writes {', '.join(patterns)}, or "
            "leave the state off the row"
        )


def _dropped(stmt: Statement, entry: Policy, emission: Emission, model: pysb.Model) -> list[Agent]:
    """The states ``stmt`` writes that no rule of its row holds, each alone on its agent
    (:func:`_each_state`): on what the statement makes, looked for in the rules' products; on any
    other agent in their reactants and the amounts their rates read, a state the statement changes
    (:func:`_state_unwritten`) on either side. An agent the row's own scheme leaves out drops
    nothing: a step may leave its enzyme unread. INDRA's transphosphorylation writes its substrate
    beside the enzyme's open bond (``E(s=ANY) % S(Y99='p')``), so the two are looked for apart."""
    from .schemes import role_agents

    molecules = getattr(entry, "molecules", None)

    def agents(stmt: Statement) -> dict[str, Agent]:
        found = role_agents(stmt)
        if molecules is None and isinstance(stmt, Transphosphorylation):
            first, *rest = stmt.enz.bound_conditions
            found["sub"] = first.agent
            found["enz"] = copy(stmt.enz)
            found["enz"].bound_conditions = [BoundCondition(_bare(first.agent)), *rest]
        return found

    sides = [
        side for rule in (model.rules[name] for name in emission.rules)
        for side in [(rule.reactant_pattern, rule.product_pattern),
                     (rule.product_pattern, rule.reactant_pattern)][: 1 + rule.is_reversible]
    ]
    taken = [cp for before, _ in sides for cp in before.complex_patterns if cp is not None]
    taken += [cp for name in emission.amounts
              for cp in model.observables[name].reaction_pattern.complex_patterns]
    made = [cp for _, after in sides for cp in after.complex_patterns if cp is not None]
    makes = isinstance(stmt, (Conversion, IncreaseAmount, PopulationTransition))
    unwritten = agents(_state_unwritten(stmt))
    dropped = []
    for role, agent in agents(stmt).items():
        if molecules is not None and molecules.isdisjoint({role, _n(agent.name)}):
            continue
        kept = {state.matches_key() for state in _each_state(unwritten[role])}
        for state in _each_state(agent):
            if makes and role.startswith(stmt._agent_order[-1]):
                held = made
            else:
                held = taken if state.matches_key() in kept else taken + made
            pattern = _pattern(model, state)
            if not any(match_complex_pattern(pattern, cp) for cp in held):
                dropped.append(state)
    return dropped


def _each_state(agent: Agent) -> Iterator[Agent]:
    """``agent`` once for each state it writes, with that state alone, a partner's own states in
    their bond: ``E{pS1, !Q{pS9}}`` as ``E{pS1}`` and ``E{!Q{pS9}}``."""
    yield from (_bare(agent, mods=[mod]) for mod in agent.mods)
    yield from (_bare(agent, mutations=[mutation]) for mutation in agent.mutations)
    if agent.activity is not None:
        yield _bare(agent, activity=agent.activity)
    if agent.location is not None:
        yield _bare(agent, location=agent.location)
    for condition in agent.bound_conditions:
        partner = condition.agent
        for state in (condition.is_bound and [*_each_state(partner)]) or [_bare(partner)]:
            yield _bare(agent, bound_conditions=[BoundCondition(state, condition.is_bound)])


def _complex(model: pysb.Model, state: Agent) -> pysb.ComplexPattern:
    """One of :func:`_each_state` as a scheme writes it: a partner of no state of its own as
    ``q=ANY``."""
    stated = any(next(_each_state(c.agent), None) for c in state.bound_conditions)
    return pysb.ComplexPattern(agent_pattern(model, state, partners=stated), None)


def _pattern(model: pysb.Model, state: Agent) -> pysb.ComplexPattern:
    """One of :func:`_each_state` as any rule holds it, whatever the modified site is bound to, as
    INDRA writes it (``S9=('p', WILD)``)."""
    if state.mods:
        return as_complex_pattern(get_monomer_pattern(model, state))
    return _complex(model, state)


def _refuse_unchanging(
    built: list[Binding], emissions: list[Emission], model: pysb.Model
) -> None:
    """Refuse a row that built a rule whose two sides are the same: the model would not contain
    what the row asserts, and the rule's constant would be fitted to nothing. A state written on
    an agent holds on both sides of a rule that sets it (:func:`_state_unwritten`), so the
    message names the agents' written states."""
    for b, emission in zip(built, emissions):
        if emission.joint:  # one that changes nothing is no sum of its rows' (`add_up`)
            continue
        stmt, policy, prefix = b.claim, b.policy, b.key
        for name in emission.rules:
            rule = model.rules[name]
            if not _unchanging(rule):
                continue
            written = [
                _agent_said(a) for a in stmt.real_agent_list()
                if a.mods or a.activity or a.location or a.bound_conditions
            ]
            raise MechanismError(
                f"row {prefix!r}: {type(stmt).__name__} under {policy!r} builds "
                f"`{rule.rule_expression}`, which changes nothing"
                + (
                    f": the row writes {', '.join(written)}, and a state written on an agent holds "
                    "on both sides of a rule that sets it. Leave the state the statement changes "
                    "off its agent, or give the row a mechanism that sets it"
                    if written
                    else ". Give the row a mechanism whose rule changes something"
                )
            )


def _role_of(roles: Iterable[tuple[str, Agent]], agent: Agent) -> str | None:
    """How a joint binding's rate names ``agent``, of its ``roles``
    (:func:`schemes._agents`): the bare role holding that form, else one by position."""
    found = sorted((t for t, a in roles if name_key(a) == name_key(agent)),
                   key=lambda t: (bool(re.search(r"_\d+$", t)), t))
    return found[0] if found else None


def _agent_said(agent: Agent) -> str:
    from .notation import agent_text

    try:
        return agent_text(agent.to_json())
    except ValueError:  # what the notation cannot write
        return str(agent)


def _unchanging(rule: pysb.Rule) -> bool:
    """Whether ``rule``'s products are its reactants written alike, complex for complex. Not
    PySB's ``is_equivalent_to``, which refuses a pattern that is not concrete (INDRA's
    transphosphorylation writes its enzyme ``egfr=ANY``)."""
    return Counter(map(str, rule.reactant_pattern.complex_patterns)) == Counter(
        map(str, rule.product_pattern.complex_patterns)
    )


def _add(model: pysb.Model, *components) -> None:
    for component in components:
        model.add_component(component)


def default_state(monomer: pysb.Monomer) -> dict:
    """The state a molecule of ``monomer`` starts in, and a rule makes a new one in: every site
    free or in its first state, the first location of :func:`_emit`'s order (the cytoplasm where
    the rows place it there, else where a move takes it from and none to (:func:`_left_from`), else
    the rows' first by name). Not the first INDRA met, as its own ``set_base_initial_condition``
    takes: that was whichever row came first."""
    return {site: monomer.site_states.get(site, [None])[0] for site in monomer.sites}


def refuse_shared_site(a: Agent) -> None:
    """Refuse ``a`` asked bound at once to two partners the model gives one site."""
    held: dict[str, str] = {}
    for b in (b.agent for b in a.bound_conditions if b.is_bound):
        if held.setdefault(site := get_binding_site_name(b), b.name) != b.name:
            raise MechanismError(
                f"{a.name} is asked bound to {held[site]} and {b.name} at once, and the model "
                f"gives it one site for both (`{site}`), named after either: rename one, or ask "
                "for one of them")


def agent_pattern(
    model: pysb.Model, agent: Agent, fresh=lambda name: False, partners: bool = True
) -> list:
    """``agent`` as the molecules it writes: its own stated sites (a modification as its state,
    not INDRA's ``(state, WILD)``, which on a product bonds to nothing), and for each ``is_bound``
    condition the partner, built the same way and bonded on the sites INDRA names after each other.

    ``fresh(monomer name)`` says whether a molecule is NEW — made by the rule rather than carried
    over from a reactant, which BioNetGen maps by type in order — and a new molecule is written in
    full: every unstated site in its default state (:func:`default_state`). A pattern on the left,
    or a molecule carried over, leaves unstated sites unstated, so they keep what they had.

    With ``partners`` off a bound condition stays "bound to something" and builds no partner:
    BioNetGen's DeleteMolecules deletes every molecule a pattern names, so a release names only
    the molecule it removes.
    """
    bonds = count(1)

    def visit(a: Agent, partner: tuple | None) -> list:
        monomer = model.monomers[_n(a.name)]
        stated = get_site_pattern(a)
        unknown = sorted(set(stated) - set(monomer.sites))
        if unknown:
            raise MechanismError(f"{a.name} states sites {unknown} that no statement gives it")
        state = _plain(stated, bound=False)
        if fresh(monomer.name):
            for site, value in default_state(monomer).items():
                state.setdefault(site, value)
        bound = []
        refuse_shared_site(a)
        for condition in a.bound_conditions:
            if condition.is_bound and not partners:
                state[get_binding_site_name(condition.agent)] = ANY
            elif condition.is_bound:
                bond = next(bonds)
                state[get_binding_site_name(condition.agent)] = bond
                bound += visit(condition.agent, (get_binding_site_name(a), bond))
        if partner is not None:
            state[partner[0]] = partner[1]
        return [monomer(**state), *bound]

    return visit(agent, None)


def _sides(model: pysb.Model, before: list[Agent], after: list[Agent], partners: bool = True):
    """The two sides of one rule turning ``before`` into ``after``, each agent a complex (or, with
    ``partners`` off, the reactant molecule alone, :func:`agent_pattern`). A product molecule
    beyond the reactant molecules of its type is new."""
    lhs = [pysb.ComplexPattern(agent_pattern(model, a, partners=partners), None) for a in before]
    carried = Counter(mp.monomer.name for cp in lhs for mp in cp.monomer_patterns)

    def fresh(name: str) -> bool:
        carried[name] -= 1
        return carried[name] < 0

    rhs = [pysb.ComplexPattern(agent_pattern(model, a, fresh, partners or not any(
        a is b for b in before)), None) for a in after]
    let_go(lhs, rhs)
    return ReactionPattern(lhs), ReactionPattern(rhs)


def let_go(lhs: list, rhs: list) -> None:
    """Free, in ``rhs``, each molecule carried out of a complex of ``lhs`` it was taken in, its
    bond unwritten (`A{!B} -> A + B`), the enzyme beside it apart (K of `S{!K} -> S{!K, pS1} by
    K`)."""
    taken: dict[str, list[dict]] = {}
    for mp in (mp for cp in lhs for mp in cp.monomer_patterns):
        taken.setdefault(mp.monomer.name, []).append(mp.site_conditions)
    for mp in (mp for cp in rhs for mp in cp.monomer_patterns):
        was = of.pop(0) if (of := taken.get(mp.monomer.name)) else {}
        for site in (s for s, x in was.items() if isinstance(
                x[1] if isinstance(x, tuple) else x, int)):
            mp.site_conditions.setdefault(site, None)


def _one_rule(stmt, model, prefix, policy, before, after, name, delete_molecules=False):
    """One irreversible mass-action rule ``before >> after`` at ``<prefix>_k``."""
    k = pysb.Parameter(f"{prefix}_k", 1.0, _export=False)
    lhs, rhs = _sides(model, before, after, partners=not delete_molecules)
    rule = pysb.Rule(
        f"{prefix}_{name}",
        RuleExpression(lhs, rhs, False),
        k,
        delete_molecules=delete_molecules,
        _export=False,
    )
    complete([rule])
    _add(model, k, rule)
    return Emission(
        (type(stmt).__name__, policy), prefix, rules=(rule.name,), parameters=(k.name,)
    )


#: Mass action written from the statement's own agents, as complexes in the states it writes.
MASS_ACTION = "mass_action"
#: The same rule, with BioNetGen's DeleteMolecules: a consumed molecule leaves its partners free.
RELEASE = "release"


@mechanism(PopulationTransition, MASS_ACTION)
def _transition(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """First-order transfer, ``k·source``."""
    _refuse_half_written((stmt,), [prefix])
    k = pysb.Parameter(f"{prefix}_k", 1.0, _export=False)
    source, target = _sides(model, [stmt.source], [stmt.target])
    rule = pysb.Rule(
        f"{prefix}_transition", RuleExpression(source, target, False), k, _export=False
    )
    _add(model, k, rule)
    return Emission(
        ("PopulationTransition", "mass_action"),
        prefix,
        rules=(rule.name,),
        parameters=(k.name,),
    )


#: The policy of a modification lost at a steady rate, with no named enzyme.
BASAL = "basal"
#: The same, which also takes apart the complexes the modification held together.
DISSOCIATIVE = "dissociative"


def _state_unwritten(stmt: Statement) -> Statement:
    """``stmt`` with the state it changes left off the agent it changes it on: the modified site,
    the regulated activity, the location. For the entries whose sides INDRA's
    ``get_monomer_pattern(..., extra_fields=...)`` builds, which puts the agent's written state
    over the rule's, so "AKT1{pS473} is dephosphorylated at S473" built ``pS473 >> pS473``.
    Schemes still read the agents as written."""
    stmt = copy(stmt)
    if isinstance(stmt, Modification) and stmt.sub is not None:
        stmt.sub = _without_site(stmt.sub, stmt._get_mod_condition())
    elif isinstance(stmt, Autophosphorylation):
        stmt.enz = _without_site(stmt.enz, stmt._get_mod_condition())
    elif isinstance(stmt, Transphosphorylation) and stmt.enz.bound_conditions:
        first, *rest = stmt.enz.bound_conditions
        first = copy(first)
        first.agent = _without_site(first.agent, stmt._get_mod_condition())
        stmt.enz = copy(stmt.enz)
        stmt.enz.bound_conditions = [first, *rest]
    elif isinstance(stmt, RegulateActivity):
        stmt.obj = _without_activity(stmt.obj, stmt.obj_activity)
    elif isinstance(stmt, (Gef, Gap)):
        stmt.ras = _without_activity(stmt.ras, "gtpbound")
    elif isinstance(stmt, Translocation):
        stmt.agent = copy(stmt.agent)
        stmt.agent.location = None
    return stmt


def _object(stmt: Statement) -> Agent:
    """The agent a control row (:data:`_CONTROL`) turns."""
    return stmt.obj if isinstance(stmt, RegulateActivity) else stmt.ras


def _without_site(agent: Agent, mod: ModCondition) -> Agent:
    site = get_mod_site_name(mod)
    agent = copy(agent)
    agent.mods = [m for m in agent.mods if get_mod_site_name(m) != site]
    return agent


def _without_activity(agent: Agent, activity: str) -> Agent:
    agent = copy(agent)
    if agent.activity is not None and agent.activity.activity_type == activity:
        agent.activity = None
    return agent


def _no_enzyme(stmt: Statement, prefix: str, policy: str) -> None:
    """Refuse a row under ``policy``, `basal` or `dissociative`, whose statement names an enzyme: the
    rule has no place for one, so the enzyme the row asserts would be left out of the model without a
    word."""
    if stmt.enz is not None:
        others = sorted(
            p for c, p in REGISTRY if c == type(stmt).__name__ and p not in (BASAL, DISSOCIATIVE)
        )
        raise MechanismError(
            f"row {prefix!r}: `{policy}` is a modification with no enzyme, and this statement names "
            f"{stmt.enz.name}, which it would leave out of the model. Drop the enzyme from the "
            f"statement, or give the row a policy that uses it: {others}"
        )


def _basal_removal(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``k·[modified]``: the modification comes off at a steady rate. INDRA's own default builds
    nothing for a removal with no enzyme, so without this a modification can only accumulate —
    and a transient modification could never decay."""
    _no_enzyme(stmt, prefix, BASAL)
    mod = stmt._get_mod_condition()
    site = get_mod_site_name(mod)
    unmod, modified = states[mod.mod_type]
    k = pysb.Parameter(f"{prefix}_k", 1.0, _export=False)
    sub = _state_unwritten(stmt).sub
    before = get_monomer_pattern(model, sub, extra_fields={site: modified})
    after = get_monomer_pattern(model, sub, extra_fields={site: unmod})
    rule = pysb.Rule(f"{prefix}_removal", before >> after, k, _export=False)
    _add(model, k, rule)
    return Emission(
        (type(stmt).__name__, BASAL),
        prefix,
        rules=(rule.name,),
        parameters=(k.name,),
    )


def _conversion(policy: str, delete_molecules: bool) -> Policy:
    def apply(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
        """``k·[subj]·Π[obj_from]``: the reactants, each the complex its agent writes, become the
        products in the states theirs write; ``subj`` catalyses. INDRA's own Conversion takes one
        reactant, so a homodimerisation (2 A -> A:A) had no route."""
        if not stmt.obj_from:
            raise MechanismError(f"row {prefix!r}: a Conversion needs obj_from")
        _refuse_half_written((stmt,), [prefix])
        catalyst = [stmt.subj] if stmt.subj is not None else []
        return _one_rule(
            stmt,
            model,
            prefix,
            policy,
            catalyst + list(stmt.obj_from),
            catalyst + list(stmt.obj_to or []),
            "conversion",
            delete_molecules,
        )

    return apply


@mechanism(IncreaseAmount, MASS_ACTION)
def _synthesis(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``k·[subj]``: obj is made, from nothing or catalysed by ``subj``, in the state the
    statement writes."""
    catalyst = [stmt.subj] if stmt.subj is not None else []
    return _one_rule(
        stmt,
        model,
        prefix,
        MASS_ACTION,
        catalyst,
        catalyst + [stmt.obj],
        "synthesis",
    )


mechanism(Conversion, MASS_ACTION)(_conversion(MASS_ACTION, False))
mechanism(Conversion, RELEASE)(_conversion(RELEASE, True))


@mechanism(IncreaseAmount, "self_renewal")
def _self_renewal(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``k·[subj]·[obj]``: obj makes more of itself (a proliferating population). INDRA reads
    "X increases X" as nothing, and IncreaseAmount
    with no subject makes obj from nothing, which also starts it empty."""
    catalyst = [stmt.subj] if stmt.subj is not None else []
    return _one_rule(
        stmt,
        model,
        prefix,
        "self_renewal",
        catalyst + [stmt.obj],
        catalyst + [stmt.obj, stmt.obj],
        "renewal",
    )


def _basal_addition(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``k·[unmodified]``: the modification goes on at a steady rate, with no named enzyme — a
    basal, ligand-independent modification. The counterpart of :func:`_basal_removal`."""
    _no_enzyme(stmt, prefix, BASAL)
    mod = stmt._get_mod_condition()
    site = get_mod_site_name(mod)
    unmod, modified = states[mod.mod_type]
    k = pysb.Parameter(f"{prefix}_k", 1.0, _export=False)
    sub = _state_unwritten(stmt).sub
    before = get_monomer_pattern(model, sub, extra_fields={site: unmod})
    after = get_monomer_pattern(model, sub, extra_fields={site: modified})
    rule = pysb.Rule(f"{prefix}_addition", before >> after, k, _export=False)
    _add(model, k, rule)
    return Emission(
        (type(stmt).__name__, BASAL),
        prefix,
        rules=(rule.name,),
        parameters=(k.name,),
    )


for _cls in get_all_descendants(AddModification):
    mechanism(_cls, BASAL)(_basal_addition)


def _plain(pattern: dict, bound: bool = True) -> dict:
    """A site pattern with INDRA's ``(state, WILD)`` reduced to the state; without ``bound``, its
    sites "bound to something" (``ANY``) left out too, for a caller that writes each bond itself."""
    return {
        site: value[0] if isinstance(value, tuple) else value
        for site, value in pattern.items()
        if bound or value is not ANY
    }


def _binding_sites(monomer: pysb.Monomer) -> list[str]:
    return [site for site in monomer.sites if site not in monomer.site_states]


def _rate_constants(model: pysb.Model, prefix: str, *kinds: str) -> list[pysb.Parameter]:
    parameters = [pysb.Parameter(f"{prefix}_{kind}", 1.0, _export=False) for kind in kinds]
    _add(model, *parameters)
    return parameters


@mechanism(Complex, "stated")
def _stated_binding(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``kf·[a]·[b] - kr·[a:b]``, both directions in the states the members write. INDRA's own
    dissociation reads unconditioned members, so a complex comes apart at the same rate in every
    state — an internalised receptor–ligand complex dissociating at the surface rate. A
    one-way dissociation is this entry with ``kf`` bound to 0 (:func:`bind`)."""
    if len(stmt.members) != 2:
        raise MechanismError(f"row {prefix!r}: `stated` binds exactly two members; see `assembly`")
    a, b = stmt.members
    pa = model.monomers[_n(a.name)](**_plain(get_site_pattern(a)))
    pb = model.monomers[_n(b.name)](**_plain(get_site_pattern(b)))
    sa, sb = get_binding_site_name(b), get_binding_site_name(a)
    kf, kr = _rate_constants(model, prefix, "kf", "kr")
    rule = pysb.Rule(
        f"{prefix}_binding",
        pa(**{sa: None}) + pb(**{sb: None}) | pa(**{sa: 1}) % pb(**{sb: 1}),
        kf,
        kr,
        _export=False,
    )
    _add(model, rule)
    return Emission(
        ("Complex", "stated"),
        prefix,
        rules=(rule.name,),
        parameters=(kf.name, kr.name),
    )


@mechanism(Complex, "assembly")
def _assembly(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``kf·Π[member]``: every member, free, joins the whole complex in one irreversible step,
    bonded as a spanning tree — each member to the first earlier one with which it shares a free
    pair of sites. Members may repeat (A with two B), which INDRA's
    ``multi_way`` cannot: it gives a monomer one site per partner type and overwrites it. Note
    BioNetGen's symmetry factor for identical reactants (``A + A`` runs at ``kf/2``)."""
    members = stmt.members
    monomers = [model.monomers[_n(m.name)] for m in members]
    used: list[set] = [set() for _ in members]
    bonds: list[dict] = [{} for _ in members]
    for i in range(1, len(members)):
        for j in range(i):
            si, sj = get_binding_site_name(members[j]), get_binding_site_name(members[i])
            if si in monomers[i].sites and sj in monomers[j].sites and si not in used[i] and sj not in used[j]:
                n = sum(len(b) for b in bonds) // 2 + 1
                used[i].add(si), used[j].add(sj)
                bonds[i][si] = bonds[j][sj] = n
                break
        else:
            raise MechanismError(
                f"row {prefix!r}: {members[i].name} has no free binding site to join the complex by"
            )
    lhs = rhs = None
    for agent, monomer, bond in zip(members, monomers, bonds):
        stated = {**_plain(get_site_pattern(agent)), **{s: None for s in _binding_sites(monomer)}}
        left, right = monomer(**stated), monomer(**{**stated, **bond})
        lhs = left if lhs is None else lhs + left
        rhs = right if rhs is None else rhs % right
    (kf,) = _rate_constants(model, prefix, "kf")
    rule = pysb.Rule(f"{prefix}_assembly", lhs >> rhs, kf, _export=False)
    _add(model, rule)
    return Emission(
        ("Complex", "assembly"),
        prefix,
        rules=(rule.name,),
        parameters=(kf.name,),
    )


@mechanism(Complex, "nondepleting")
def _nondepleting(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """The receptor (first member) binds a copy of the ligand (second) at ``kf·[R]·[L]``, the free
    ligand pool unchanged, and the bound copy is removed at ``kr`` from any receptor state, the
    receptor freed: a ligand in excess, its free pool unchanged by binding."""
    if len(stmt.members) != 2:
        raise MechanismError(f"row {prefix!r}: `nondepleting` takes a receptor and a ligand")
    receptor, ligand = stmt.members
    rec = model.monomers[_n(receptor.name)]
    lig = model.monomers[_n(ligand.name)]
    r_site, l_site = get_binding_site_name(ligand), get_binding_site_name(receptor)
    free = lig(**{**_plain(get_site_pattern(ligand)), l_site: None})
    copy = pysb.ComplexPattern(
        agent_pattern(model, Agent(ligand.name, db_refs=ligand.db_refs), fresh=lambda n: True),
        None,
    ).monomer_patterns[0]
    stated = rec(**_plain(get_site_pattern(receptor)))
    kf, kr = _rate_constants(model, prefix, "kf", "kr")
    occupy = pysb.Rule(
        f"{prefix}_occupy",
        free + stated(**{r_site: None})
        >> free + stated(**{r_site: 1}) % copy.monomer(**{**copy.site_conditions, l_site: 1}),
        kf,
        _export=False,
    )
    vacate = pysb.Rule(
        f"{prefix}_vacate",
        lig(**{l_site: ANY}) >> None,
        kr,
        delete_molecules=True,
        _export=False,
    )
    _add(model, occupy, vacate)
    return Emission(
        ("Complex", "nondepleting"),
        prefix,
        rules=(occupy.name, vacate.name),
        parameters=(kf.name, kr.name),
    )


def _processive(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``kf·[enz]·[sub]``: one step sets the stated site and every other site of the same type
    the substrate writes as unmodified — a multi-site motif modified in one step, which single-site
    steps cannot take from unmodified to fully modified without an intermediate."""
    mod = stmt._get_mod_condition()
    unmod, modified = states[mod.mod_type]
    site = get_mod_site_name(mod)
    sites = [site] + [
        get_mod_site_name(m)
        for m in stmt.sub.mods
        if m.mod_type == mod.mod_type and not m.is_modified and get_mod_site_name(m) != site
    ]
    sub = model.monomers[_n(stmt.sub.name)]
    stated = _plain(get_site_pattern(stmt.sub))
    before = sub(**{**stated, **{s: unmod for s in sites}})
    after = sub(**{**stated, **{s: modified for s in sites}})
    (kf,) = _rate_constants(model, prefix, "kf")
    if stmt.enz is None:
        rule = pysb.Rule(f"{prefix}_processive", before >> after, kf, _export=False)
    else:
        enz = get_monomer_pattern(model, stmt.enz)
        rule = pysb.Rule(f"{prefix}_processive", enz + before >> enz + after, kf, _export=False)
    _add(model, rule)
    return Emission(
        (type(stmt).__name__, "processive"),
        prefix,
        rules=(rule.name,),
        parameters=(kf.name,),
    )


for _cls in get_all_descendants(AddModification):
    mechanism(_cls, "processive")(_processive)


def _dissociative(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``k·[modified]``, with no enzyme, for the free substrate AND for every complex an EARLIER
    row forms around it, which then falls apart into its free members: a modified complex that
    comes apart once the modification is removed. Only complexes earlier rows have built
    are seen, so list this row after them."""
    _no_enzyme(stmt, prefix, DISSOCIATIVE)
    mod = stmt._get_mod_condition()
    site = get_mod_site_name(mod)
    unmod, modified = states[mod.mod_type]
    monomer = model.monomers[_n(stmt.sub.name)]
    need = {**_plain(get_site_pattern(stmt.sub)), site: modified}
    free = {b: None for b in _binding_sites(monomer)}
    (k,) = _rate_constants(model, prefix, "k")
    rules = [
        pysb.Rule(
            f"{prefix}_free",
            monomer(**{**need, **free}) >> monomer(**{**need, **free, site: unmod}),
            k,
            _export=False,
        )
    ]
    seen: list = []
    for rule in list(model.rules):
        for cp in rule.product_pattern.complex_patterns:
            if cp is None or len(cp.monomer_patterns) < 2 or any(cp.is_equivalent_to(o) for o in seen):
                continue
            if not all(
                isinstance(mp.site_conditions.get(b, "?"), int) or mp.site_conditions.get(b, "?") is None
                for mp in cp.monomer_patterns
                for b in _binding_sites(mp.monomer)
            ):
                continue
            seen.append(cp)
            for i, mp in enumerate(cp.monomer_patterns):
                if mp.monomer is not monomer or any(
                    _plain({s: mp.site_conditions.get(s)}).get(s) != v
                    for s, v in need.items()
                    if s not in free
                ):
                    continue
                products = None
                for j, other in enumerate(cp.monomer_patterns):
                    state = {
                        s: v for s, v in _plain(other.site_conditions).items()
                        if s not in _binding_sites(other.monomer)
                    }
                    if j == i:
                        state[site] = unmod
                    part = other.monomer(**state, **{b: None for b in _binding_sites(other.monomer)})
                    products = part if products is None else products + part
                rules.append(
                    pysb.Rule(f"{prefix}_release{len(rules)}", cp.copy() >> products, k, _export=False)
                )
    _add(model, *rules)
    return Emission(
        (type(stmt).__name__, DISSOCIATIVE),
        prefix,
        rules=tuple(r.name for r in rules),
        parameters=(k.name,),
    )


for _cls in get_all_descendants(RemoveModification):
    mechanism(_cls, DISSOCIATIVE)(_dissociative)

for _cls in get_all_descendants(RemoveModification):
    mechanism(_cls, BASAL)(_basal_removal)


#: The policy name every INDRA statement type answers to: INDRA's own default assembly, so every
#: statement INDRA can read has at least one entry. It is what an INDRA warm start is built with,
#: and the baseline the library's own entries extend.
INDRA_DEFAULT = "indra_default"


def _indra(name: str) -> Policy:
    """INDRA's own ``name`` policy for a statement; what it added is read off the model, before
    against after. Its parameters are renamed ``<prefix>_<kind>`` (``kf``, ``kr``, ``Km``...):
    INDRA's own names (``kf_ar_phosphorylation_1``) say neither which row minted them nor which
    statement, and an agent widening a bound had to look each one up. What a Conversion or an
    IncreaseAmount makes is in the states the row writes, which INDRA drops, and its other sites
    in their default (:func:`default_state`). A Conversion with no product builds nothing, as
    INDRA's own does with several reactants: INDRA names its constant after the first product, and
    indexed past the end of none (:func:`_refuse_ruleless` names the entries that build it)."""
    entry = INDRA_DEFAULT if name == "default" else f"indra_{name}"

    def apply(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
        before = {c.name for c in model.all_components()}
        indra = PysbAssembler()
        indra.processed_policies = {stmt.uuid: IndraPolicy(name)}
        try:
            if not isinstance(stmt, Conversion) or stmt.obj_to:
                indra._dispatch(_state_unwritten(stmt), "assemble", model, BaseAgentSet(), {})
        except UnknownPolicyError as exc:
            raise MechanismError(
                f"INDRA has no {name} assembly for {type(stmt).__name__}", cause="library_gap"
            ) from exc
        except DanglingBondError:
            pass  # multi_way, of a member written bound: no rule, which `_refuse_ruleless` refuses
        added = [c for c in model.all_components() if c.name not in before]
        for parameter in (c for c in added if isinstance(c, pysb.Parameter)):
            renamed = f"{prefix}_{parameter.name.split('_')[0]}"
            # INDRA builds with PySB's global export off, which `rename` still tries to update.
            parameter._export = False
            parameter.rename(
                renamed
                if renamed not in model.parameters.keys()
                else f"{renamed}_{parameter.name}"
            )
        rules = [c for c in added if isinstance(c, pysb.Rule)]
        if isinstance(stmt, (Conversion, IncreaseAmount)) and name != "interactions_only":
            products = stmt.obj_to if isinstance(stmt, Conversion) else [stmt.obj]
            for rule in rules:
                rule.product_pattern.complex_patterns[-len(products):] = [
                    pysb.ComplexPattern(agent_pattern(model, a, fresh=lambda _: True), None)
                    for a in products
                ]
        return Emission(
            (type(stmt).__name__, entry),
            prefix,
            rules=tuple(rule.name for rule in rules),
            parameters=tuple(c.name for c in added if isinstance(c, pysb.Parameter)),
        )

    # The monomer pass (:func:`assemble`) must run the same policy: ``two_step`` gives the enzyme
    # and substrate the binding site its complex forms on, which the default pass does not.
    apply.indra_policy = name
    return apply


_indra_default = _indra("default")


def _degradation(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``k·[subj]·[obj]``, INDRA's degradation, but what the obj is bound to is let go, not
    deleted with it (a ligand degraded while bound leaves its receptor behind)."""
    emission = _indra_default(stmt, model, prefix)
    for name in emission.rules:
        model.rules[name].delete_molecules = True
    return emission


def _dispatch_name(cls: type[Statement]) -> str:
    """The name INDRA's ``_dispatch`` looks a statement class's policies up by."""
    if issubclass(cls, RemoveModification) and cls in modclass_to_modtype:
        return modclass_to_modtype[cls]
    if issubclass(cls, RegulateActivity):
        return "regulateactivity"
    return cls.__name__.lower()


_INDRA_ASSEMBLY = {n for n, f in vars(_indra_assembler).items() if "_assemble_" in n and callable(f)}

for _cls in {c for base in statement_whitelist for c in (base, *get_all_descendants(base))}:
    mechanism(_cls, INDRA_DEFAULT)(_degradation if _cls is DecreaseAmount else _indra_default)
    # Every OTHER policy INDRA itself implements for this type, as ``indra_<policy>``: two_step
    # (enzyme-substrate complex, then release), michaelis_menten, hill, multi_way,
    # interactions_only. Only the pairs INDRA defines: its dispatch falls back to the default
    # without a word when a policy is missing, which would build one model under another's name.
    # Not atp_dependent, whose rate reads an ATP no statement names (:func:`refuse_unnamed`).
    for _name in sorted(_INDRA_ASSEMBLY):
        _kind, _policy = _name.split("_assemble_")
        if _kind == _dispatch_name(_cls) and _policy not in ("default", "one_step", "atp_dependent"):
            mechanism(_cls, f"indra_{_policy}")(_indra(_policy))
