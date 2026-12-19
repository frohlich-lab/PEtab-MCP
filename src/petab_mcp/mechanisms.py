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
from collections.abc import Callable, Iterable
from collections import Counter
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from fractions import Fraction
from itertools import count, permutations
from itertools import product as _product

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
    SelfModification,
    Statement,
    Translocation,
    Transphosphorylation,
    get_all_descendants,
    modclass_to_modtype,
)
from indra.assemblers.pysb.assembler import _n, get_site_pattern
from indra.assemblers.pysb.sites import get_binding_site_name
from pysb import ANY
from pysb.core import (
    ComponentDuplicateNameError,
    ReactionPattern,
    RuleExpression,
    as_complex_pattern,
    time,
)

from .errors import MechanismError
from .regulation import RECORDED, _observables
from .statements import (
    JOIN,
    REGULATOR_NAME,
    Composed,
    PopulationTransition,
    name_key,
    named_agents,
)
from .statements import roles as statement_roles


@dataclass(frozen=True)
class Emission:
    """What one instantiation added. The binding record, and the unit ``revise`` addresses."""

    entry: tuple[str, str]
    prefix: str
    roles: dict[str, str]
    rules: tuple[str, ...]
    parameters: tuple[str, ...]
    #: The row's binding (:func:`bind`): kind -> the shared id or the number that replaced
    #: ``<prefix>_<kind>``. Empty for a row that binds nothing.
    bound: dict[str, str | float] = field(default_factory=dict)
    #: The sites the row's scheme (:mod:`schemes`) gave molecules that had none such, and no
    #: earlier row's scheme had: molecule -> site -> its states (none for a binding site).
    sites_added: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    #: The amounts the row's scheme rates read besides its regulators: each one's observable ->
    #: the amount as the rate writes it (``ERK{pY187}``, ``sub(T202='p')``), which the model must
    #: form (:func:`problem_sbml.to_antimony`).
    amounts: dict[str, str] = field(default_factory=dict)
    #: The regulators the row's chain implies (:attr:`implied`) whose kind its net rate records
    #: otherwise (:func:`regulation.record`), by the kind implied and position:
    #: ``modulated_by_0`` -> ``inhibited_by``, ``inhibited_by_1`` -> ``modulated_by``.
    derived: dict[str, str] = field(default_factory=dict)
    #: What the regulators are signed on, kept to sign them again on another version's bounds:
    #: the row's net rate and the amounts each regulator reads (:func:`regulation.stored`), or
    #: why it has none.
    rate: dict = field(default_factory=dict)
    #: The implied regulators a chain's rate takes as reactants (:func:`_enter`), by position
    #: (``inhibited_by_0``): ligands or enzymes of the net rate (:func:`regulation.net_rate`), not
    #: amounts it reads.
    regulator_molecules: tuple[str, ...] = ()
    #: The rows one joint binding builds with this one (:data:`statements.JOIN`), its own among
    #: them, all sharing its rules and parameters; empty for a row bound alone.
    joint: tuple[str, ...] = ()
    #: For the row a coarse-grained chain ends with, the drivers of its reaction its rate reads or
    #: takes as reactants (:func:`_coarse_grained`), by kind, each agent's JSON: signed and traced
    #: (:func:`statements.row_regulators`).
    implied: dict[str, list[dict]] = field(default_factory=dict)
    #: For that row, the rows whose steps fold into its rate, in the binding's order.
    folded: tuple[str, ...] = ()
    #: For that row, the reaction the chain's conversions compose into (:func:`_compose`), where it
    #: is not its own statement's: what its net rate is the rate of (:func:`regulation.net_rate`),
    #: :meth:`statements.Composed.to_json`.
    reaction: dict = field(default_factory=dict)
    #: For that row, the forms the chain folds away, each ``{"agent", "any"}``: what its conversions
    #: fold away (:func:`_compose`), which no other row, readout or seed may take or make; or, with
    #: ``"amount"``, a molecule folded out of the rule and read nowhere, which none may make or take
    #: away, nor seed at what the conditions set (:func:`refuse_unfolded`).
    folded_forms: tuple[dict, ...] = ()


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
    sum is expanded only within :data:`SIGN_TERMS`."""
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


def _as_one(rate: sympy.Expr, names) -> tuple[sympy.Expr, sympy.Symbol]:
    """``rate`` as written, every name positive, ``names`` read as one amount; and that amount:
    whether a read moves it at all (a row's trace). Signs are read on reactions
    (:func:`regulation._reading`)."""
    rate = rate.xreplace({s: sympy.Symbol(s.name, positive=True) for s in rate.free_symbols})
    x = sympy.Symbol(names[0], positive=True)
    return rate.xreplace({sympy.Symbol(m, positive=True): x for m in names}), x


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


_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")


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
        f"{instead} A rate that reads an amount or `time` is a written mechanism (its `rate`, or "
        "a scheme's `amount(<pattern>)`)"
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
    """``text`` as an Expression over shared ids, named after the parameter it replaces. Read
    over placeholder symbols first: sympy raised on `kcat Km` and `2kcat`, and PySB on `kcat,Km`
    (a tuple), out of make_changes unexplained."""
    tokens = _RATE_TOKENS.findall(text)
    names = sorted({t for t in tokens if _IDENTIFIER.fullmatch(t)} - set(_RATE_FUNCTIONS))
    try:
        trial = sympy.sympify(
            text.replace("^", "**"),
            locals={**{n: sympy.Symbol(n) for n in names}, **_RATE_FUNCTIONS},
        )
    except (sympy.SympifyError, SyntaxError, TypeError, ValueError):
        trial = None
    if "".join(tokens) != text or not isinstance(trial, sympy.Expr):
        raise MechanismError(
            f"row {prefix!r} binds {name!r} to {text!r}, which is no expression: a binding is a "
            "shared id (`k_on`), a number, or arithmetic over ids and numbers with "
            "exp/log/sqrt/piecewise (`KD*kf_on`)"
        )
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
#: allows.
_RATE_TOKENS = re.compile(
    r"\s+|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[A-Za-z_]\w*|[<>]=?|[-+*/^(),]"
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


def _how_ids_enter(names, problem_ids: dict[str, str], amounts: str) -> list[str]:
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
        f"maps to, written by that agent's own name and sites, not by this id: {amounts}."
        if species else "",
    ]


#: What each of the two rate languages reads, said in every refusal of a rate's names
#: (:func:`refuse_rate_names`), so a rule of one is not carried into the other.
IN_RATE = (
    "A `rate` re-rates an existing entry's reaction: it reads a role by its bare name, already "
    "its amount, and takes no `amount()`."
)
IN_SCHEME = (
    "A `scheme`'s rate reads an amount only as `amount(<pattern>)`, a role's too, and takes no "
    "`piecewise`."
)


def refuse_rate_names(
    rate: str,
    policy: str,
    unknown: list[str],
    allowed: list[str],
    also: str,
    amounts: str,
    problem_ids: dict[str, str] | None = None,
    roles=(),
) -> None:
    """Refuse a rate naming ``unknown``, names other than the ``allowed`` (``also`` says what else
    it may contain), with the closest allowed ones; and for a starting amount, an id of the problem
    or one of the ``roles`` (a scheme reads them only as amounts), how ``amounts`` are read.
    ``roles`` given, the rate is a scheme's (:data:`IN_SCHEME`), else a written ``rate``'s
    (:data:`IN_RATE`)."""
    from .model_edits import closest_symbols

    problem_ids = problem_ids or {}
    inits = [n for n in unknown if n.endswith("_init")]
    bare = [n for n in unknown if n in roles]
    wrapped = sorted(set(re.findall(r"\bamount\(\s*(\w+)\s*\)", rate))) if not roles else []
    new = [n for n in unknown if n not in (*inits, *bare, *problem_ids) and n != "amount"]
    close = [
        f"{u} -> {' or '.join(map(repr, c))}"
        for u in new
        if (c := closest_symbols(u, allowed + list(_RATE_FUNCTIONS)))
    ]
    sentences = [
        f"rate {rate!r} of {policy!r} may name only {allowed}{also}; it names {unknown}.",
        *_how_ids_enter(unknown, problem_ids, amounts),
        IN_SCHEME if roles else IN_RATE,
        f"Did you mean: {'; '.join(close)}?" if close else "",
        f"{inits}: `<name>_init` is the amount a species starts at, and a rate does not read it; "
        f"read the amount itself, {amounts}." if inits else "",
        f"Write {', '.join(f'`amount({r})`' for r in bare)}." if bare else "",
        f"Write {', '.join(f'`{r}`, not `amount({r})`' for r in wrapped)}." if wrapped else "",
        "Declare each new constant in the mechanism's `parameters`; it is minted per row as "
        "`<prefix>_<name>`." if new else "",
    ]
    raise MechanismError(" ".join(s for s in sentences if s))


#: A name a written mechanism's own parameter may take: ASCII, as SBML ids are.
_PARAMETER_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
#: Names a written mechanism's parameter may not take: what a rate reads otherwise, and the
#: components the mechanism builds beside its parameters (``<prefix>_rate``, the base entry's
#: ``<prefix>_base_<kind>``; a scheme's rules ``<prefix>_r<i>`` and rates ``<prefix>_rate<i>_<j>``).
_TAKEN = re.compile(
    rf"time|amount|exp|log|sqrt|piecewise|rate(?:\d+_\d+\w*)?|r\d+|base_\w*|{REGULATOR_NAME.pattern}"
)


def refuse_declared(policy: str, declared, roles) -> None:
    """Refuse ``declared`` parameters that cannot be new constants: a name no SBML id takes, or
    one the rate reads otherwise (a role, a list role by position) or a component the mechanism
    builds takes."""
    bad = sorted(n for n in declared if not _PARAMETER_NAME.fullmatch(n) or keyword.iskeyword(n))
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
            "`r<i>`, `rate<i>_<j>` and `base_...` name what the mechanism builds. Name each "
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


def written(
    definition: dict,
    library: dict[tuple[str, str], Policy],
    problem_ids: dict[str, str] | None = None,
) -> Policy:
    """Compile a mechanism the agent wrote: the reaction of an existing entry (``based_on``) with
    a new ``rate``.

    Only the rate is the agent's. The reaction — what is consumed, what is produced — stays the
    base entry's, and the rate is a COEFFICIENT that mass action multiplies by every reactant's
    amount, catalysts included, so a rate that stays non-negative can never drive an amount
    negative (``kcat / (Km + sub)`` is Michaelis-Menten). The rate names the statement type's roles
    (``enz``, ``sub``, ``source``...), each the amount of that agent as the statement writes it —
    a list role by position (``obj_from_0``), or by its own name when it holds one agent; the
    definition's ``parameters``, each minted as ``<prefix>_<name>`` (and shared by a row's
    binding, :func:`bind`); ``time``; exp, log, sqrt, and ``piecewise(value, condition, ...,
    otherwise)``, its conditions comparisons over the same names (:func:`_piecewise`). A scheme (:func:`schemes.compile_scheme`) declares the
    constants its rates name the same way.

    A joint rate (``statement_type`` ``Phosphorylation+Phosphorylation``) coarse-grains a causal
    chain (:func:`_coarse_grained`): it re-rates the reaction of the row joined last, its
    ``based_on`` an entry of that row's type, and reads the roles of every row by position
    (``enz_0``). The catalysts the folded rows change leave
    the reaction (MEK of RAF -> MEK -> ERK); each input of theirs (RAF) is read in the rate or
    enters it as a reactant, which mass action multiplies in; and each driver the rate reads, and
    each input it takes as a reactant, is the regulator of that reaction the chain implies, which
    the reaction's net rate signs, so an input that lowers it is read in it.

    ``problem_ids`` (id to :data:`SHIPPED`, :data:`CONDITION` or :data:`SPECIES`) are names no
    rate reads and no declared parameter takes: a refusal naming one says how it enters instead,
    through a row's binding or as an amount.
    """
    stmt_type, policy = definition["statement_type"], definition["policy"]
    types = stmt_type.split(JOIN)
    # A joint rate re-rates the reaction of the chain's end, the binding's last row.
    base_key = (types[-1], definition.get("based_on", INDRA_DEFAULT))
    if (stmt_type, policy) in REGISTRY:
        raise MechanismError(f"{(stmt_type, policy)} is a built-in mechanism; name yours apart")
    try:
        roles = [r for t in types for r in statement_roles(t)]
    except NotAStatementName:
        raise MechanismError(
            f"{stmt_type!r} is no statement type, nor several joined by {JOIN!r}; "
            "`list_mechanisms` names them"
        ) from None
    if len(types) > 1 and definition.get("scheme"):
        raise MechanismError(
            f"{policy!r} gives a scheme for {stmt_type}, but a binding joining rows folds "
            f"them into a `rate` on the reaction of the row joined last (`based_on` an entry "
            f"of {types[-1]}): write a rate, or bind the rows apart, each with a scheme of its "
            "own")
    if len(types) > 1:
        roles += [f"{r}_{i}" for i, t in enumerate(types) for r in statement_roles(t)]
    amounts = "`amount(<pattern>)`" if definition.get("scheme") else "a role (`sub`)"
    declared = list(definition.get("parameters") or [])
    refuse_declared(policy, declared, roles)
    if shadow := sorted(set(declared) & set(problem_ids or {})):
        raise MechanismError(
            " ".join(
                [
                    f"{policy!r} declares {shadow} in `parameters`, each a new parameter minted "
                    "per row as `<prefix>_<name>`: name yours apart.",
                    *(h for h in _how_ids_enter(shadow, problem_ids, amounts) if h),
                ]
            )
        )
    if definition.get("scheme"):
        from .schemes import compile_scheme

        if definition.get("rate"):
            raise MechanismError(f"{policy!r} gives a scheme and a rate; a scheme carries its rates")
        return compile_scheme(definition, problem_ids)
    if not definition.get("rate"):
        raise MechanismError(f"{policy!r} gives neither a `scheme` nor a `rate`")
    if base_key not in library:
        raise MechanismError(f"no mechanism {base_key} to base {policy!r} on")
    if len(types) > 1 and getattr(library[base_key], "scheme", None):
        raise MechanismError(
            f"{policy!r} is based on {base_key[1]!r}, a scheme, but a binding joining rows "
            f"re-rates the reaction the server composes from them: base it on a library entry of "
            f"{types[-1]} (`list_mechanisms`), or bind the rows apart")
    names = set(declared)
    rate = definition["rate"]
    tokens = _RATE_TOKENS.findall(rate)
    # A list role by its agent's position, then, joined, its statement's (`obj_from_0_1`).
    positional = re.compile(rf"^(?:{'|'.join(map(re.escape, roles))})(?:_\d+){{1,2}}$")
    unknown = sorted(
        {t for t in tokens if t[:1].isalpha() or t[:1] == "_"}
        - names
        - set(roles)
        - set(_RATE_FUNCTIONS)
        - {"time"}
        - {t for t in tokens if positional.match(t)}
    )
    allowed = sorted(names) + roles + ["time"]
    also = " (a list role by position, e.g. obj_from_0) and exp/log/sqrt/piecewise"
    if unknown:
        refuse_rate_names(rate, policy, unknown, allowed, also, amounts, problem_ids)
    value = parse_rate(rate)
    refuse_unread(policy, declared, tokens)
    base = library[base_key]

    def policy_fn(
        stmt: Statement | tuple[Statement, ...],
        model: pysb.Model,
        prefix: str,
    ) -> Emission:
        written_rows = stmt if isinstance(stmt, tuple) else (stmt,)
        chain, drivers, folded, composed, forms, steps = (
            _coarse_grained(stmt, prefix, model) if isinstance(stmt, tuple)
            else ((stmt,), [], set(), None, [], set())
        )
        stmt, mint = chain[-1], prefix.replace(JOIN, "_")
        # The base's own parameters go unused once re-rated; kept apart from the written ones.
        try:
            emitted = base(stmt, model, f"{mint}_base")
        except MechanismError as exc:
            if JOIN not in prefix:
                raise
            raise MechanismError(
                f"binding {prefix!r}: its mechanism is based on {base_key[1]!r}, which refuses the "
                f"reaction of row {prefix.split(JOIN)[-1]!r}: "
                + str(exc).split(": ", 1)[-1].split(". ")[0]
                + ". Base it on an entry that builds that reaction"
            ) from exc
        if len(emitted.rules) != 1 or model.rules[emitted.rules[0]].is_reversible:
            if not emitted.rules and isinstance(stmt, Modification) and stmt.enz is None:
                # `X is phosphorylated` under a mechanism based on indra_default: INDRA builds a
                # modification only through its enzyme, so there was nothing to re-rate.
                raise MechanismError(
                    f"row {prefix!r}: {base_key} builds no reaction for a modification without "
                    "an enzyme. Name the enzyme (`E phosphorylates X`), or base the mechanism on "
                    "`basal`, the library's enzyme-less modification"
                )
            raise MechanismError(
                f"{base_key} builds {len(emitted.rules)} reaction(s) for this statement; a written "
                "mechanism re-rates exactly one irreversible reaction"
            )
        from .schemes import _agents, _role_names, _which, empty_role, role_agents

        params = {n: pysb.Parameter(f"{mint}_{n}", 1.0, _export=False) for n in sorted(names)}
        agents, filled = _agents(chain), _role_names(chain)
        used = {t for t in tokens if t in agents}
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
        if missing := sorted({t for t in tokens if t in roles or positional.match(t)} - set(agents)):
            stmt, role = _which(chain, missing[0])
            at = next(i for i, s in enumerate(chain) if s is stmt)
            if len(chain) > 1 and (each := spelt(role, at)):
                raise MechanismError(
                    f"binding {prefix!r}: the rate of {policy!r} reads `{missing[0]}`, which holds "
                    f"{len(each)} agents: read each by its item, then its statement's position: "
                    + ", ".join(each))
            if len(chain) > 1 and (each := [k for i in range(len(chain)) for k in spelt(role, i)]):
                raise MechanismError(
                    f"binding {prefix!r}: the rate of {policy!r} reads `{missing[0]}`, which row "
                    f"{prefix.split(JOIN)[at]!r} leaves empty: read the {role} of the row naming "
                    "it, by its item, then its row's position: " + ", ".join(each))
            raise MechanismError(
                empty_role(prefix, f"the rate of {policy!r}", stmt, role)
                + "; a role holding several agents is read by position (`obj_from_0`)"
            )
        rule = model.rules[emitted.rules[0]]
        if len(chain) > 1:
            from .overlap import actions

            # The base's reaction, re-rated or the steps composed into it, turns the states the
            # row turns: not a binding alone (`indra_interactions_only`'s `K + S >> K:S` for a
            # phosphorylation).
            if (_turns(stmt) or isinstance(stmt, (IncreaseAmount, DecreaseAmount))) and not any(
                    len(t) == 2 or t[2][0] != t[3][0] for t in actions(rule)[0].turns):
                raise MechanismError(
                    f"binding {prefix!r}: its mechanism is based on {base_key[1]!r}, whose "
                    f"reaction makes none of what row {prefix.split(JOIN)[-1]!r} claims: base it "
                    "on an entry that builds that reaction (`list_mechanisms`)")
            if composed is not None:
                _rebuild(rule, model, composed)
                # What a step takes and the last gives back as it was is a catalyst of the
                # composite (E of E + S -> ES -> E + P).
                folded = folded - {_n(a.name) for a in composed.takes if any(
                    _form(x) == _form(a) for x, e in composed.makes if e > 0)}
            _fold(rule, folded)
        from .constraints import _subject
        from .statements import taken_and_made

        rows = prefix.split(JOIN)
        read_by = {_form(agents[s.name]) for s in value.free_symbols if s.name in agents}
        read_names = {_n(agents[s.name].name) for s in value.free_symbols if s.name in agents}
        left = [cp for cp in rule.reactant_pattern.complex_patterns if cp is not None]
        right = [cp for cp in rule.product_pattern.complex_patterns if cp is not None]
        present = {mp.monomer.name for cp in [*left, *right] for mp in cp.monomer_patterns}
        takes, makes = ((composed.takes, composed.makes) if composed is not None
                        else taken_and_made(stmt))
        # What the steps make for the rows after them, not the last row's own product.
        between = {_n(a.name) for i in [*steps, len(chain) - 1]
                   for a in taken_and_made(written_rows[i])[0]}
        if composed is not None and (only := sorted(read_names & between & {
                _n(a.name) for a, e in makes if e > 0} - {_n(a.name) for a in takes})):
            raise MechanismError(
                f"binding {prefix!r}: its rate reads {only[0]}, which its steps compose away: the "
                f"reaction makes {only[0]} and takes "
                f"{', '.join(sorted({a.name for a in takes})) or 'nothing'}, so that read is of its "
                "own product, absent until it runs. Read what the reaction takes, or bind the rows "
                "apart"
            )

        entered_by = {_n(a.name) for a in takes}
        inputs = _inputs(written_rows, chain, set(range(len(chain) - 1)), rows)
        _refuse_looped(rows, inputs, between - entered_by)
        role, own = partial(_role_of, agents.items()), _subject(chain[-1])
        _refuse_fed_back(prefix, [(i, x) for i, s_ in enumerate(chain[:-1]) for x in (
            _subject(s_), *_feeding(s_, chain)) if x is not None], takes, makes, own, chain[-1])
        # An input the reaction takes leaves a trace where its read moves the rate (its sign is
        # read on the reactions, :func:`regulation.read_coefficients`).
        moving = {_form(a) for _, a in inputs if a is not None and _n(a.name) in present and (
            reads_a := sorted(s.name for s in value.free_symbols
                              if s.name in agents and _form(agents[s.name]) == _form(a)))
            and _direction(*_as_one(value, reads_a)) != 0}
        # A driver of a molecule the reaction has drives it in the form the reaction has it.
        here = {_form(x) for x in [*named_agents(stmt), *takes, *(x for x, _ in makes)]}
        clashing = [a for _, a, _ in drivers if _n(a.name) in present and _form(a) not in here
                    and not any(_compatible(a, t, set()) for t in takes if t.name == a.name)]
        if clash := sorted(map(_agent_said, clashing)):
            # Written alike, a molecule the reaction takes or makes is one in two roles.
            reacting = {_n(x.name) for x in [*takes, *(x for x, _ in makes)]}
            raise MechanismError(
                f"binding {prefix!r}: {', '.join(clash)}, which a row before the last drives its "
                "reaction with, is in that reaction in another form, which would stand for it: "
                + ("bind the rows apart" if any(_n(a.name) in reacting for a in clashing)
                   else "write them alike, or bind the rows apart")
            )
        stated: dict[str, list[Agent]] = {}
        entering = []
        for kind, agent, source in drivers:
            if _n(agent.name) not in present and (source or _form(agent) in read_by):
                stated.setdefault(kind, []).append(agent)
                if _form(agent) not in read_by:
                    entering.append(agent)
        if twice := sorted(n for n, c in Counter(_n(a.name) for a in entering).items() if c > 1):
            raise MechanismError(
                f"binding {prefix!r}: {', '.join(twice)} would enter the reaction twice, in two "
                "forms its rows name, and mass action would multiply it in twice: read them in the "
                "rate, or bind the rows apart"
            )
        # Isozymes (`GLC -> G6P` by HK1 and by HK2) are two ways in: entering, mass action would
        # multiply their catalysts, as if each needed the other.
        starts = _start_locations(chain)
        if twins := next(((i, j) for i in sorted(steps) for j in sorted(steps) if i < j
                          and _twins(chain[i], chain[j], starts) and any(
                              _subject(chain[k]) is not None and _n(_subject(chain[k]).name) in {
                                  _n(a.name) for a in entering} for k in (i, j))), None):
            i, j = twins
            raise MechanismError(
                f"binding {prefix!r}: rows {rows[i]!r} and {rows[j]!r} make the same of the same, "
                "two ways in, and their catalysts entering the reaction unread, mass action would "
                "multiply them, as if each needed the other: read each in the rate (`"
                + " + ".join(role(_subject(chain[k])) for k in (i, j)) + "`), or bind the rows "
                "apart"
            )
        # Each input of a folded row (:func:`_inputs`) is read or enters; one the reaction has, read
        # where its read moves the rate.
        live = {_form(a) for given in stated.values() for a in given} | read_by
        mine = partial(_own_catalyst, chain)

        def made_read(k: int, x: Agent) -> bool:
            """Whether the rate reads what row ``k`` makes of ``x`` as the chain reads it, which
            stands for ``x`` (`TF{-pS1} is phosphorylated` as `TF` is), its bonds or not (read,
            `NFKB{~IKB}` moved is the form the row takes): a row converting it alone, not a
            binding, whose members may share a name."""
            row = written_rows[k]
            return _subject(row) is None and not isinstance(row, Complex) and any(
                y.name == x.name and {_form(r := _without_made(y, [row])), _form(Agent(
                    r.name, mods=r.mods, location=r.location, activity=r.activity,
                    mutations=r.mutations))} & read_by
                for y, e in taken_and_made(row)[1] if e > 0)

        for k, x in inputs:
            if k in steps and (x is None or _n(x.name) in entered_by or mine(x)):
                continue  # mass action takes it, or the reaction's own catalyst makes both steps
            inside = x is not None and _n(x.name) in present
            if x is None or mine(x) or not (_form(x) in moving if inside else (
                    _form(x) in live or made_read(k, x))):
                subject = x is not None and getattr(_subject(chain[k]), "name", None) == x.name
                raise MechanismError(
                    f"binding {prefix!r}: row {rows[k]!r} folds into the rate of row {rows[-1]!r} "
                    "with nothing carrying its effect: "
                    + ("it has no subject, no row drives it, and it converts nothing the rate "
                       "could read: bind it apart" if x is None else
                       f"{'its subject' if subject else 'its input'} {_agent_said(x)} is the last "
                       "row's own catalyst, which the rate reads as that alone: bind the rows "
                       "apart" if mine(x)
                       else
                       f"{_agent_said(x)}, an input of it, is in the reaction too, so only a read "
                       "of it "
                       f"moving the rate carries the row: read it by its role (`{role(x)}`), or "
                       "bind the row apart" if inside else
                       f"{_agent_said(x)}, an input of it, is read nowhere: read it by its role "
                       f"(`{role(x)}`), or bind the row apart")
                )
        _refuse_two_roles(prefix, written_rows, chain, rows, set(range(len(chain) - 1)) - steps)
        # What a folded step uses up, read, keeps the amount the rate follows: one no other row
        # may make, its loss folded away.
        forms = [{**f, "read": True} if f.get("amount") and _n(
            Agent._from_json(f["agent"]).name) in read_names else f
            for f in _but_sources(forms, [x for _, x in inputs if x is not None])]
        # What folded rows change that the rule neither holds nor reads (MEK of RAF -> MEK -> ERK
        # read nowhere, a GEF two hops up) is no longer followed: nothing else may make or take it
        # away, and the form the last row asks of it, which no rule asks for now, is its start one.
        # What it takes is composed away, not folded out: it asks no form of a catalyst.
        asks = {_n(a.name): a for a in named_agents(stmt)
                if not any(t.name == a.name for t in taken_and_made(stmt)[0])}
        bonds = {frozenset({_n(m.name), _n(bc.agent.name)}) for s_ in chain[:-1]
                 for m, e in taken_and_made(s_)[1] if e > 0 for bc in m.bound_conditions
                 if bc.is_bound}
        unfollowed = sorted(folded - present - read_names)
        if off := [asks[name] for name in sorted(folded - present)
                   if name in asks and _form(asks[name]) not in read_by
                   and _off_default(model, asks[name], bonds)]:
            raise MechanismError(
                f"binding {prefix!r}: row {rows[-1]!r} asks for `{_agent_said(off[0])}`"
                f", which folding `{'`, `'.join(rows[:-1])}` takes out of its reaction, and its "
                f"rate reads it nowhere, so the rate no longer asks for that form: read it by its "
                f"role (`{role(off[0])}`), so what forms it drives the reaction, or bind the rows "
                "apart"
            )
        counted = {_n(Agent._from_json(f["agent"]).name) for f in forms
                   if f.get("amount") or f["any"]}
        forms += [{"agent": (a := asks.get(name, Agent(name))).to_json(),
                   "any": not (_facets(a) or a.bound_conditions), "amount": True}
                  for name in unfollowed if name not in counted]
        position = {
            _form(a): f"{kind}_{i}" for kind, given in stated.items() for i, a in enumerate(given)
        }
        at = {form: p for form, p in position.items() if form in read_by}
        observables: dict[str, pysb.Observable] = {}
        amounts = {
            name: observables.setdefault(
                at.get(_form(agents[name]), name),
                pysb.Observable(f"{mint}_{at.get(_form(agents[name]), name)}",
                                get_monomer_pattern(model, agents[name]), _export=False),
            )
            for name in sorted(used | (set(agents) & set(roles)))
        }
        if len(chain) > 1:
            _enter(rule, [partial(get_monomer_pattern, model, a) for a in entering])
            # Its own name, so a row stating what the chain's end strips to (`MEK phosphorylates
            # ERK`) builds INDRA's rule of its own. INDRA builds it exported, into no module's
            # globals for PySB to rename it in.
            rule._export = False
            rule.rename(f"{mint}_r0")
        _add(model, *params.values(), *observables.values())
        read = {**params, **amounts, "time": time}
        coefficient = over(sympy.sympify(rate.replace("^", "**"), locals={
            **{n: sympy.Symbol(n) for n in read}, **_RATE_FUNCTIONS}), read)
        expression = pysb.Expression(f"{mint}_rate", coefficient, _export=False)
        _add(model, expression)
        # The base's own rate constant is left unreferenced; the SBML export drops it.
        rule.rate_forward = expression
        return Emission(
            (stmt_type, policy),
            prefix,
            emitted.roles,
            rules=(rule.name,),
            parameters=tuple(p.name for p in params.values()),
            regulator_molecules=tuple(position[_form(a)] for a in entering),
            implied={kind: [a.to_json() for a in given] for kind, given in stated.items()},
            folded=tuple(prefix.split(JOIN)[:-1]),
            reaction=composed.to_json() if composed is not None else {},
            folded_forms=tuple(forms),
        )

    policy_fn.indra_policy = getattr(base, "indra_policy", "default")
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
    taken, given = taken_and_made(over[-1])
    target = _subject(over[-1]) or next(iter(taken), None)
    if target is None:  # a synthesis from nothing: no agent of it a row could drive
        made = next((a.name for a, effect in given if effect > 0), "it")
        raise MechanismError(
            head + f"Its last statement has no subject or reactant a row could drive: give it the "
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
    rows: list[tuple],
    entities: dict[str, Agent] | None = None,
    library: dict[tuple[str, str], Policy] = REGISTRY,
    inputs=frozenset(),
) -> tuple[pysb.Model, list[Emission]]:
    """Build the whole model from ``(statement, policy, prefix)`` rows, each optionally with a
    fourth element, its parameter binding (:func:`bind`), and a fifth, the key of the joint binding
    it is one of (``r1+r2``, :data:`statements.JOIN`),
    whose rows carry its policy and parameter binding alike and are built and bound once.

    ``entities`` (species id to ``Agent``, from the problem's entity map) joins the monomer
    pass, so a species the problem observes has its monomer and sites even when no row names it.
    ``inputs`` are the condition inputs no agent stands for (:func:`bind`).
    """
    rows = [(*row, *[None] * (5 - len(row))) for row in rows]
    model, emissions, agents, added = _emit(rows, entities, library)
    _refuse_ruleless(rows, emissions, library, model)
    _refuse_unchanging(rows, emissions, model)
    # Bound once every row has minted its own: bound as each row was built, a row sharing a LATER
    # row's `back_k` made it a new shared id, and that row's own `back_k` then clashed with it.
    merged: dict[str, object] = {}
    joined: dict[str, Emission] = {}
    for i, (emission, row) in enumerate(zip(emissions, rows)):
        if not row[3]:
            continue
        if not row[4]:
            emissions[i] = bind(model, emission, row[3], merged, set(entities or {}), inputs)
            continue
        if row[4] not in joined:
            joined[row[4]] = bind(model, replace(emission, prefix=row[4]), row[3], merged,
                                  set(entities or {}), inputs)
        # Each row keeps its own emission (the chain's end, what its rate implies), bound alike.
        emissions[i] = replace(emission, parameters=joined[row[4]].parameters,
                               bound=joined[row[4]].bound)
    return model, [
        replace(e, sites_added={
            name: {site: list(agents.agents[name].site_states.get(site, [])) for site in sites}
            for name, sites in names.items() if sites
        })
        for e, names in zip(emissions, added)
    ]


def _emit(
    rows: list[tuple], entities, library
) -> tuple[pysb.Model, list[Emission], BaseAgentSet, list[dict[str, list[str]]]]:
    """:func:`assemble`'s ``rows``, each of five elements, built into one model before any is
    refused or bound: the model, each row's emission, the monomer pass's agents and the sites each
    row's scheme added. The rows a joint binding joins share one emission, under each one's prefix
    and roles, its sites added on the first."""
    rows = [(*row, *[None] * (5 - len(row))) for row in rows]
    units = _units(rows)
    stmts = [row[0] for row in rows]
    # INDRA's monomer pass collects every site its own statement types imply; it skips the
    # vocabulary in :mod:`statements`, whose agents carry only the sites their own conditions
    # name, so those are added directly. A joint rate reads a control row as an input, the state it
    # makes left off every agent (:func:`_coarse_grained`), so that row gives no site.
    read = {id(rows[j][0]) for *_, at in units if len(at) > 1
            for j in at[:-1] if isinstance(rows[j][0], _CONTROL)}
    indra = PysbAssembler([stmt for stmt in stmts if id(stmt) not in read])
    indra.processed_policies = {
        stmt.uuid: IndraPolicy(_monomer_policy(policy, library)) for stmt, policy, *_ in rows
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
    added: list[dict[str, list[str]]] = [{} for _ in rows]
    for stmt, policy, prefix, at in units:
        entry = library.get(entry_key(stmt, policy))
        if not hasattr(entry, "scheme_sites"):
            continue
        before = {name: set(base.sites) for name, base in agents.agents.items()}
        for agent, site, site_states in entry.scheme_sites(stmt, given, prefix):
            base = agents.get_create_base_agent(agent)
            if site is not None:
                base.create_site(site, site_states)
        added[at[0]] = {
            name: [s for s in base.sites if s not in before.get(name, ())]
            for name, base in agents.agents.items()
        }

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
    from .schemes import emitted_roles

    emissions: list[Emission] = [None] * len(rows)
    # Joint bindings first: a chain's end is built by INDRA under the name a row stating what it
    # strips to would take, before the chain names it its own.
    for stmt, policy, prefix, at in sorted(units, key=lambda unit: len(unit[3]) == 1):
        try:
            emission = instantiate(stmt, model, policy, prefix, library)
        except ComponentDuplicateNameError as exc:
            raise MechanismError(
                f"{'binding' if JOIN in prefix else 'row'} {prefix!r} names a parameter or rule as "
                f"another row or binding names its own ({str(exc).split(': ')[-1]}: "
                "`<prefix>_<name>`, joined prefixes by `_`): rename one of the rows"
            ) from exc
        for i in at:
            emissions[i] = emission if len(at) == 1 else replace(
                emission, prefix=rows[i][2], roles=emitted_roles(rows[i][0]),
                joint=tuple(prefix.split(JOIN)),
                **({} if i == at[-1] else {"implied": {}, "folded": (), "regulator_molecules": (),
                                           "reaction": {}, "folded_forms": ()}),
            )
    return model, emissions, agents, added


def _units(rows: list[tuple]) -> list[tuple]:
    """``rows`` as they are built, ``(statement, policy, prefix, positions)``: a row bound alone as
    itself, and the rows of one joint binding once, their statements in its order under its key,
    linked up (:func:`_refuse_unlinked`)."""
    at = {row[2]: i for i, row in enumerate(rows)}
    units, seen = [], set()
    for i, (stmt, policy, prefix, _, joint) in enumerate(rows):
        if not joint:
            units.append((stmt, policy, prefix, (i,)))
        elif joint not in seen:
            seen.add(joint)
            members = tuple(at[p] for p in joint.split(JOIN))
            over = tuple(rows[j][0] for j in members)
            _refuse_unlinked(joint, over)
            units.append((over, policy, joint, members))
    return units


def _refuse_unlinked(joint: str, over: tuple[Statement, ...]) -> None:
    """Refuse joint binding ``joint`` unless its statements link up, each sharing an agent (by
    name) with its last, directly or through the rest: one mechanism reads one network."""
    names, end = [{a.name for a in named_agents(s)} for s in over], len(over) - 1
    reached, frontier = {end}, [end]
    while frontier:
        i = frontier.pop()
        for j in set(range(len(over))) - reached:
            if names[i] & names[j]:
                reached.add(j)
                frontier.append(j)
    if apart := [p for j, p in enumerate(joint.split(JOIN)) if j not in reached]:
        raise MechanismError(
            f"binding {joint!r}: {apart} share no agent with row {joint.split(JOIN)[-1]!r}, nor "
            "through the others. A binding joins rows that link up, as `RAF phosphorylates MEK` "
            "and `MEK phosphorylates ERK` do through MEK: bind the others apart"
        )


#: The statements a chain reads as control: each changes an activity, which drives the row after it
#: as an input of that row's rate. Any other statement a chain folds is a conversion, a step of the
#: reaction it feeds (:func:`_compose`).
_CONTROL = (RegulateActivity, Gef, Gap)


def _turns(stmt: Statement) -> dict[str, dict]:
    """The states ``stmt`` turns, by agent (none it leaves as it was): each to the value it turns
    it to."""
    from .statements import taken_and_made

    if isinstance(stmt, Complex):  # `P{pS1} binds P` makes neither the other's state
        return {}
    taken, given = taken_and_made(stmt)
    return {a.name: {k: _facets(a).get(k) for k in keys} for a, e in given if e > 0
            for b in taken if b.name == a.name and (keys := _changed(b, a))}


def _made_states(stmt: Statement) -> dict[str, dict]:
    """The states ``stmt`` makes a molecule new in, by agent (``A -> C{activity:on}``)."""
    from .statements import taken_and_made

    taken, given = taken_and_made(stmt)
    return {a.name: _facets(a) for a, e in given if e > 0 and all(t.name != a.name for t in taken)}


def _turn(stmt: Statement) -> tuple[str, tuple, object]:
    """The one state a control row (:data:`_CONTROL`) turns: its object's name, the state, and the
    value it turns it to (:func:`_turns`)."""
    ((name, turned),) = _turns(stmt).items()
    ((key, value),) = turned.items()
    return name, key, value


def _links(a: Statement, b: Statement, starts: dict | None = None) -> set[str]:
    """How ``a`` drives ``b``, a link of a causal chain: ``"catalyst"`` where it changes the agent
    that drives ``b``, its catalyst or the enzyme of a self-modification
    (:func:`constraints._subject`), as ``RAF phosphorylates MEK`` drives ``MEK phosphorylates
    ERK``; ``"takes"`` where it makes an agent ``b`` takes (``A -> B`` before ``B -> C``);
    ``"input"`` where a control row acts on a state ``b`` turns too. All need the forms to agree but
    for the states ``a`` changes: inhibiting E in the nucleus drives no row of E in the cytoplasm.
    Which links a chain keeps is :func:`_chain_links`'s."""
    from .constraints import _subject
    from .statements import taken_and_made

    driver = _subject(b)
    out = set()
    same = [x for x in _changes(a) if driver is not None and x.name == driver.name]
    moved = {k for x in same for y in same for k in _changed(x, y)}
    if any(_compatible(x, driver, moved) for x in same):
        out.add("catalyst")
    control = isinstance(a, _CONTROL)
    taken, given = taken_and_made(a)
    made = [x for x, e in given if e > 0] + (list(a.members) if isinstance(a, Complex) else [])
    turned = {k for x in taken for y in made for k in _changed(x, y)}
    if _undoes(a, b):
        return out
    # A control row turns one state, so the row it drives may write the other; a step feeds a row
    # only with what it makes as made (two kinases of one site act side by side).
    new = {x.name for x in made} - {x.name for x in taken}
    if any(x.name == t.name and _compatible(x, t, turned if control else set())
           and (x.name not in new or _new_may_be(x, t, starts)) for x in made
           for t in taken_and_made(b)[0]):
        # A control row on the state ``b`` turns too drives it as an input, feeding it nothing
        # (cetuximab before EGF's activation of EGFR, a GEF before a GAP).
        out.add("input" if control and _turn(a)[1] in _turns(b).get(_turn(a)[0], {}) else "takes")
    return out


def _undoes(a: Statement, b: Statement) -> bool:
    """Whether step ``a`` puts back what ``b`` changes (a phosphatase after its kinase), making
    nothing else ``b`` asks for (``S{pT5} -> S{pS1}`` before ``S{pS1}`` is phosphorylated at T5):
    it acts beside ``b``, its way back."""
    from .statements import taken_and_made

    taken, given = taken_and_made(a)
    made = [x for x, e in given if e > 0] + (list(a.members) if isinstance(a, Complex) else [])
    return not isinstance(a, _CONTROL) and any(
        x.name == u.name and all(_facets(v).get(k) == _facets(x).get(k) for k in keys)
        and not any(_facets(u).get(k) == _facets(y).get(k) for k in _changed(x, y) - keys)
        for x, y in ((x, y) for y in made for x in taken if x.name == y.name)
        for u, v in ((u, v) for v, e in taken_and_made(b)[1] if e > 0
                     for u in taken_and_made(b)[0] if u.name == v.name)
        if (keys := _changed(x, y) & _changed(u, v)))


def _restores(stmt: Statement, starts: dict[str, str]) -> bool:
    """Whether ``stmt`` only turns a molecule back to the states it starts in (``starts``,
    :func:`_start_locations`)."""
    turned = [(n, k, v) for n, ks in _turns(stmt).items() for k, v in ks.items()]
    return bool(turned) and all(v == starts.get(n) if k == ("location",) else not v
                                for n, k, v in turned)


def _far(links: dict, end: int) -> list[int]:
    """How far each row of a chain is from its last row, ``end``, over its ``links``
    (:func:`_links`), whatever order they are written in: 1 for a row driving the last, 2 for one
    driving that; ``end + 1`` for a row reaching it no way."""
    near, ring, depth = {end: 0}, {end}, 0
    while ring:
        depth += 1
        ring = {i for (i, j), how in links.items() if how and j in ring and i not in near}
        near |= dict.fromkeys(ring, depth)
    return [near.get(i, end + 1) for i in range(end + 1)]


def _causal(links: dict, over: tuple[Statement, ...]) -> list[int]:
    """The rows of a chain ``over`` the nearer to its last row the later (:func:`_far`), of two as
    near the one feeding the last what it takes later (b of `E + S -> ES`, `ES -> E + P`, `P -> Q
    by E`), then the one fed by the other (b of `Y -> B + C`, `C -> A`, `A + B -> D`), whatever
    order they are written in."""
    end = len(over) - 1
    far = _far(links, end)

    def feeds(i: int) -> bool:
        return any("takes" in links.get((i, j), ()) for j in range(end) if j != i and far[j] == far[i])

    return sorted(range(end + 1), key=lambda i: (
        -far[i], "takes" in links.get((i, end), ()), not feeds(i), over[i].matches_key()))


def _after(links: dict, i: int) -> list[int]:
    """The rows of a chain but row ``i``, as its links hold them."""
    return [j for h, j in links if h == i]


def _chain_links(over: tuple[Statement, ...], rows: list[str]
                 ) -> tuple[dict, set[int], tuple[frozenset[int], ...]]:
    """The links among a chain's rows (:func:`_links`), the rows reaching its last, and the signs
    each can drive it with: both read off the rows' own reactions (:func:`influence.signs`). A row
    is fed (``"takes"``) only on the reaction's way: where it composes into the reaction, as a step
    feeding the last row or a step fed in turn, or where it makes a later catalyst in the form that
    row writes it (:func:`_way`), itself or through the rows it feeds (a phosphorylation, then a
    move, then a binding of what moved). A control row feeds no row it does not drive on, and is an
    input of the last row's reaction alone."""
    from .constraints import _subject
    from .influence import signs
    from .statements import taken_and_made

    end, starts = len(over) - 1, _start_locations(over)
    # A step feeds a row without the states control rows turn on what it takes (`Q becomes S` before
    # S, which P activates, acts).
    controls = [s for s in over[:-1] if isinstance(s, _CONTROL)]
    read = [_as_read(s, controls) for s in over]

    def fed(i: int, k: int) -> Statement:
        return (over if isinstance(over[i], _CONTROL) or isinstance(over[k], _CONTROL) else read)[k]

    links = {(i, j): _links(over[i], fed(i, j), starts) for i in range(end) for j in range(end + 1)
             if i != j}

    def feeds(i: int, k: int) -> bool:
        """A row feeds a row only taking what it changes in a form it drives some way (0: none); a
        control row, or a row into one, only in a state it turns."""
        way = _way(over[i], taken_and_made(fed(i, k))[0], starts)
        return way in (1, -1) if isinstance(over[i], _CONTROL) or isinstance(
            over[k], _CONTROL) else way != 0

    def up(i: int, k: int) -> bool:  # feeds row ``k`` what it takes, or its catalyst, as made
        return _way(over[i], taken_and_made(fed(i, k))[0], starts) == 1 or "catalyst" in links[
            (i, k)] and _way(over[i], [_subject(over[k])], starts) == 1

    # A row putting back what the last row or a step feeding on makes acts beside it, the other
    # way (a phosphatase beside its kinase): it feeds nothing of its own, and folds nothing away.
    # So does one putting back to its start what another folded row makes, the last row taking it
    # there: what it makes is there without it.
    beside = {i for i in range(end) for j in range(end + 1) if i != j and _undoes(over[i], over[j])
              and (j != end and _restores(over[i], starts)
                   or (j == end or any(k != i and up(j, k) for k in _after(links, j)))
                   and not any(up(i, k) for k in _after(links, i) if k != j))}
    for i, k in [(i, k) for i, k in links if i in beside]:
        links[(i, k)] = set()
    into, onward, grew = {end}, set(), True
    while grew:
        grew = False
        for j in set(range(end)) - into:
            if not isinstance(over[j], _CONTROL) and any("takes" in links[(j, k)] for k in into):
                into.add(j)
                grew = True
        for j in set(range(end)) - onward:
            if any("catalyst" in links[(j, k)] and _way(over[j], [_subject(over[k])], starts) in (1, -1)
                   or "takes" in links[(j, k)] and k in onward and feeds(j, k)
                   for k in _after(links, j)):
                onward.add(j)
                grew = True
    for (i, j), how in links.items():
        # A row composing into the reaction is fed as it takes; a control row's object it gives
        # back (a phosphorylation of TF) only in a state the control row turns.
        exempt = j in into and not (isinstance(over[i], _CONTROL) and j != end and _turn(
            over[i])[0] in {x.name for x, e in taken_and_made(over[j])[1] if e > 0})
        if j not in into | onward or not exempt and not feeds(i, j):
            how.discard("takes")
        if j != end:
            how.discard("input")  # of the last row's reaction alone: two controls side by side
    found = signs(over, rows)
    return links, {i for i, way in enumerate(found) if way}, found


def _compatible(x: Agent, y: Agent, moved: set[tuple]) -> bool:
    """Whether ``x`` and ``y`` may be one form: no state both write differs, but for ``moved``
    (:func:`_facets`), and no partner one has bound the other has free."""
    fx, fy = _facets(x), _facets(y)
    bx = {_n(bc.agent.name): bc.is_bound for bc in x.bound_conditions}
    by = {_n(bc.agent.name): bc.is_bound for bc in y.bound_conditions}
    return all(fx[k] == fy[k] for k in (fx.keys() & fy.keys()) - moved) and all(
        bx[k] == by[k] for k in bx.keys() & by.keys())


def _new_may_be(x: Agent, y: Agent, starts: dict | None = None) -> bool:
    """Whether a molecule made new as ``x`` writes it may be ``y``: unmodified, inactive and where
    it starts (``starts``, :func:`_start_locations`) where ``x`` writes no state
    (:func:`_made_new`)."""
    fx = ({("location",): starts[x.name]} if x.name in (starts or {}) else {}) | _facets(x)
    return all(fx.get(k, False) == v for k, v in _facets(y).items()
               if k[0] in ("mod", "activity") or k in fx)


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


def _changes(stmt: Statement) -> list[Agent]:
    """The agents ``stmt`` changes: what it takes and makes, by net change
    (:func:`statements._reaction`), and the partners a complex it makes binds, not one it carries
    (a move of ``M{!X}``); a transphosphorylation's, its enzyme's partner alone, the agent it
    modifies."""
    from .statements import _products, _reactants

    if isinstance(stmt, Transphosphorylation):
        return [stmt.enz.bound_conditions[0].agent] if stmt.enz.bound_conditions else []
    taken, made = _reactants(stmt), [agent for agent, _ in _products(stmt)]
    return [*taken, *made, *(bc.agent for x in made for bc in x.bound_conditions if bc.is_bound
                             and not any(t.name == x.name and any(
                                 b.is_bound and b.agent.name == bc.agent.name
                                 for b in t.bound_conditions) for t in taken))]


def _coarse_grained(
    over: tuple[Statement, ...], prefix: str, model: pysb.Model
) -> tuple[tuple[Statement, ...], list[tuple[str, Agent, bool]], set[str], Composed | None,
           list[dict], set[int]]:
    """The rows of joint binding ``prefix`` as one rate law reads them (:func:`_links`): a control
    row (:data:`_CONTROL`) left off what it acts on, its subject an input; a conversion feeding the
    last row composed into its reaction (:func:`_compose`), or, changing its catalyst, folded away
    with it (MEK of RAF -> MEK -> ERK). Returns the statements; the drivers, ``(kind, agent,
    input)``, each of the kind its rows' paths support (:func:`influence.signs`; ``modulated_by``
    where they support both); the molecules folded away; the composed reaction, ``None`` where
    none; the forms folded away (:func:`refuse_unfolded`); and the composed rows.
    Refused: a row that changes nothing (:func:`_refuse_idle`), a twin (:func:`_refuse_twin`), a
    conversion half written (:func:`_refuse_half_written`), a state the binding turns left
    unwritten (:func:`_refuse_unspelt`), rows each the other's way back
    (:func:`_refuse_reversed`) or nearly (:func:`_refuse_near_reversed`), rows that are not one
    reaction (:func:`_refuse_unbalanced`), a molecule made where the chain does not place it
    (:func:`_refuse_placed_apart`), a row changing what is both a catalyst and what a row takes
    (:func:`_refuse_one_molecule`), a step making a catalyst others give back
    (:func:`_refuse_fed_catalyst`), and a catalyst the steps take or make
    (:func:`_refuse_catalyst_reacting`)."""
    from .constraints import _subject
    from .influence import fed

    end = len(over) - 1
    rows = prefix.split(JOIN)
    _refuse_idle(over, rows)
    _refuse_twin(over, rows)
    _refuse_half_written(over, rows)
    _refuse_unspelt(over, rows)
    _refuse_placed_apart(over, rows, model)
    _refuse_near_reversed(over, rows)
    links, reached, signs = _chain_links(over, rows)
    steps = _steps(over, links, signs)
    _refuse_reversed(over, rows)
    if loose := [p for i, p in enumerate(rows) if i not in reached]:
        raise MechanismError(
            f"binding {prefix!r}: a rate re-rates the reaction of the row it joins last and folds "
            f"in the others, each driving it, but no path leads from {loose} to what row "
            f"{rows[-1]!r} makes: each row built alone, no rule of theirs leaves what a rule on "
            "the way to it reads, but by undoing it. Join the row the chain ends in last, or bind "
            "them apart"
        )
    _refuse_one_molecule(over, rows)
    _refuse_fed_catalyst(over, rows, steps)
    out = [_as_read(stmt, over[:-1]) for stmt in over]
    composed, forms = _compose(over, out, links, rows, model, signs, steps)
    _refuse_unbalanced(over, rows, steps, signs, composed)
    _refuse_catalyst_reacting(over, rows, composed, steps)

    folded = {_n(x.name) for s in over[:-1] for x in _changes(s)}
    ways: dict[tuple, tuple[set[int | None], Agent]] = {}
    for i, stmt in enumerate(out):
        if (c := _subject(stmt)) is not None:
            if not (i in steps and any(x.name == c.name for x in _changes(stmt))):  # its own
                ways.setdefault(_form(c), (set(), c))[0].update(signs[i])
        elif i != end and i not in steps and not isinstance(stmt, _CONTROL):
            # No subject and composing nothing: what it binds or converts on is the input
            # (:func:`_inputs`).
            for m in _converts_on(stmt, over, fed(over, rows)[i]):
                if not (isinstance(stmt, Complex) and _target(over, i, m)):
                    ways.setdefault(_form(m), (set(), m))[0].update(
                        _input_signs(over, rows, i, m, signs))
    for form, (found, x) in _fed_on(
            over, tuple(out), set(range(end)) - steps, signs, rows, composed).items():
        ways.setdefault(form, (set(), x))[0].update(found)
    drivers = [
        (RECORDED[found.pop() if len(found) == 1 else None], c, _n(c.name) not in folded)
        for found, c in ways.values()
    ]
    return tuple(out), drivers, folded, composed, forms, steps


def _fed_on(over: tuple[Statement, ...], read: tuple[Statement, ...], folded: set[int],
            signs: tuple[frozenset[int], ...], rows: list[str], composed: Composed | None = None
            ) -> dict[tuple, tuple[set[int], Agent]]:
    """What the rows of ``folded`` (positions) take of a chain ``over``, as ``read``
    (:func:`_as_read`), that the last row's reaction (or ``composed``) does not change: no input to
    be read (A of ``A -> B by U`` is absorbed), but signed, where the rate reads it: as the rows it
    drives (``signs``: MEK of RAF -> MEK -> ERK, what a binding acts on, :func:`_target`), and,
    used up, by what its row makes of it (:func:`influence.supplied_signs`)."""
    from .constraints import _subject
    from .influence import supplied_signs
    from .statements import taken_and_made

    takes, makes = taken_and_made(composed or read[-1])
    has = {a.name for a in [*takes, *(x for x, _ in makes)]}
    subjects = [getattr(_subject(s), "name", None) for s in read]
    supplies = supplied_signs(over, rows)
    out: dict[tuple, tuple[set[int], Agent]] = {}
    for j in (j for j in sorted(folded) if not isinstance(read[j], _CONTROL)):
        taken, given = taken_and_made(read[j])
        for x in (x for x in taken if x.name not in has):
            if isinstance(read[j], Complex) and not _target(over, j, x):
                continue
            found = {way for h, name in enumerate(subjects) if name == x.name for way in signs[h]}
            if not any(a.name == x.name for a, e in given if e > 0):
                found |= supplies[j]
            # Read too as its row writes it, the state the row turns left out.
            written = [] if isinstance(read[j], Conversion) else [
                a for a in named_agents(read[j]) if a.name == x.name]
            for a in [x, *written] if found else ():
                out.setdefault(_form(a), (set(), a))[0].update(found)
    return out


def _input_signs(over: tuple[Statement, ...], rows: list[str], i: int, c: Agent,
                 signs: tuple[frozenset[int], ...]) -> set[int]:
    """The signs input ``c`` of row ``i`` drives the chain's last row with (:func:`_chain_links`),
    a binding's member by the reactions binding it (:func:`influence.member_signs`). Refused: a
    member no path leads from."""
    from .influence import member_signs

    if not isinstance(over[i], Complex):
        return set(signs[i])
    if not (found := member_signs(over, rows).get((i, c.name), signs[i])):
        raise MechanismError(
            f"binding {JOIN.join(rows)!r}: row {rows[i]!r} binds {c.name}, but no path leads from "
            f"its binding to what row {rows[-1]!r} makes: no rule binding it leaves what a rule "
            "on the way to it reads. Write the binding without it, or bind it apart"
        )
    return set(found)


def _converts_on(stmt: Statement, over: tuple[Statement, ...], fed: frozenset[str]) -> list[Agent]:
    """What a row with no subject drives the chain ``over`` by, as it writes them: the members a
    binding binds, else the agents it converts into something (the TF a move moves to act in the
    nucleus, the X of ``X becomes K``; not the M of ``M is degraded``, which drives the chain only by
    M's loss, one other rows feed it (``fed``, :func:`influence.fed`), nor an agent acting as it
    is, as written or as taken: ``M moves from cytoplasm`` takes ``M{@cytoplasm}``)."""
    from .constraints import _subject
    from .statements import taken_and_made

    subjects = [c for s in over if (c := _subject(s)) is not None]
    if isinstance(stmt, Complex):
        return list(stmt.members)
    taken, made = taken_and_made(stmt)
    if not any(e > 0 for _, e in made):
        return []
    return [a for a in named_agents(stmt) if any(t.name == a.name for t in taken) and _n(
        a.name) not in fed and all(_form(x) != _form(c) for c in subjects
                                   for x in [a, *(t for t in taken if t.name == a.name)])]


def _inputs(written: tuple[Statement, ...], read: tuple[Statement, ...], folded: set[int],
            rows: list[str]) -> list[tuple[int, Agent]]:
    """The inputs of a chain's ``folded`` rows (positions), as ``read`` reads them
    (:func:`_as_read`): what each names as a cause, its subject or, a binding, its members. A cause
    another row makes in the state the row names it in (MEK of ``MEK{pS218}``, EGFR of
    ``EGFR{!EGF}``) stands for that row's inputs. A row's own intermediate, which the rate may read
    or absorb, is no cause of it while it has another: what it makes into a form another row names
    (K of `X binds K`, carried on as ``K{!X}``). The member of a binding another row reads free of
    the rest (RAF of `sorafenib binds RAF`, read as ``RAF{~sorafenib}``) is what it acts on, no
    cause. A row with neither that no other
    row drives (:func:`influence.fed`) is a source of its own: what it converts on
    (:func:`_converts_on`); one fed all it converts stands for the rows feeding it (REN of `AGT ->
    ANG1 by REN`, `ANG1 -> ANG2`). A catalyst rows give back alike, as a row feeding them took it,
    is a source too (E of ``E + S -> ES``, ``ES -> E + P``, which ``E inhibits K`` names)."""
    from .constraints import _subject
    from .influence import fed
    from .statements import taken_and_made

    def states(x: Agent) -> set:
        return set(_facets(x).items()) | {_n(b.agent.name) for b in x.bound_conditions if b.is_bound}

    def bound(m: Agent, takes: list[Agent]) -> list[Agent]:
        """The partners ``m`` is made bound to that it was not taken bound to."""
        return [Agent(bc.agent.name, bound_conditions=[BoundCondition(Agent(m.name))])
                for bc in m.bound_conditions if bc.is_bound and not any(
                    t.name == m.name and b.is_bound and b.agent.name == bc.agent.name
                    for t in takes for b in t.bound_conditions)]

    made = [(i, x, next((t for t in takes if t.name == x.name), None))
            for i, s in enumerate(written[:-1]) for takes, makes in [taken_and_made(s)]
            for m, e in makes if e > 0 for x in [m, *bound(m, takes)]]

    def feeding(i: int) -> set[int]:
        """The rows feeding row ``i`` what it takes, and those feeding them."""
        out, todo = set(), [i]
        while todo:
            taken = {t.name for t in taken_and_made(written[todo.pop()])[0]}
            new = {h for h, x, _ in made if x.name in taken} - out - {i}
            out |= new
            todo += new
        return out

    starts, end = _start_locations(written), len(written) - 1
    # The way back of a row feeding the last makes what it puts back no intermediate (S of PP's
    # `SP -> S` beside K's `S -> SP` before `SP -> R`): what the reaction takes all the same.
    back = {i for h in feeding(end) for i, s in enumerate(written[:-1])
            if h != i and (_reverses(s, written[h], starts) or _undoes(s, written[h]))}

    def makers(a: Agent, j: int) -> set[int]:
        """The rows but ``j`` and ways back making ``a`` in a state it is named in, but a catalyst
        of theirs: one they give back as a row feeding them took it, beside another molecule (E of
        `E + S -> ES`, `ES -> E + P`; not ES, nor PIP3 of `PIP2 -> PIP3`, `PIP3 -> PIP2`)."""
        def beside(s: Statement) -> int:
            return len(taken_and_made(s)[0])

        return {i for i, x, t in made if i != j and i not in back and x.name == a.name
                and _compatible(x, a, set())
                and (t is None or states(a) & states(x) - states(t))
                and not (all(u.name != x.name for u in taken_and_made(written[i])[0]) and any(
                    u.name == x.name and not _changed(u, x) and beside(written[h]) > 1
                    for h in feeding(i) for u in taken_and_made(written[h])[0]))}

    def causes(stmt: Statement) -> list[Agent] | None:
        """What ``stmt`` names as a cause: its subject, or a binding's members."""
        return [c] if (c := _subject(stmt)) is not None else list(stmt.members) if isinstance(
            stmt, Complex) else None

    fed_by = fed(written, rows)

    def carried(k: int, c: Agent) -> bool:
        """Whether ``c``, as row ``k`` writes it, is its own intermediate (see above)."""
        return any(k in makers(a, j) for j, s in enumerate(written) if j != k
                   for a in named_agents(s) if a.name == c.name)

    def of(k: int, seen: frozenset[int]) -> list[Agent | None]:
        if (as_read := causes(read[k])) is not None:
            pairs = list(zip(causes(written[k]), as_read))
        elif isinstance(read[k], _CONTROL):
            pairs = []
        else:
            # Made by another row only in the form the row takes it (M{@cytoplasm} of a move).
            taken = taken_and_made(read[k])[0]
            pairs = [(next((t for t in taken if t.name == c.name), c), c)
                     for c in _converts_on(read[k], written, fed_by[k])]
            if not pairs and fed_by[k]:
                return [y for i in sorted(set().union(*(
                    makers(c, k) for c in taken_and_made(read[k])[0] if _n(c.name) in fed_by[k]
                )) - seen) for y in of(i, seen | {k})]
            pairs = pairs or [(None, None)]
        pairs = [(w, c) for w, c in pairs if not (
            w is not None and isinstance(written[k], Complex) and _target(written, k, w))]
        out, absorbed = [], []
        for w, c in pairs:
            if w is not None and (by := makers(w, k)):
                out += [y for i in sorted(by - seen) for y in of(i, seen | {k})] or (
                    [c] if not states(w) else [])
            elif w is not None and carried(k, w):
                absorbed.append(c)
            else:
                out.append(c)
        return absorbed if len(absorbed) == len(pairs) else out

    return [(k, x) for k in sorted(folded) for x in of(k, frozenset({k}))]


def _refuse_looped(rows: list[str], inputs: list[tuple[int, Agent]], passed: set[str]) -> None:
    """Refuse a chain one of whose ``inputs`` (:func:`_inputs`) its steps make and use up again
    (``passed``, by name)."""
    if loop := next(((k, x) for k, x in inputs if x is not None and _n(x.name) in passed), None):
        raise MechanismError(
            f"binding {JOIN.join(rows)!r}: row {rows[loop[0]]!r} is driven by {loop[1].name}, which "
            f"the steps on the way to row {rows[-1]!r} make and use up again: they go round a "
            "loop, which composes to nothing a rate carries: bind the rows apart"
        )


def _but_sources(forms: list[dict], inputs: list[Agent]) -> list[dict]:
    """``forms`` (:attr:`Emission.folded_forms`) but the plain molecule of each of ``inputs`` a
    folded row gives back (E of ``E + S -> ES``, ``ES -> E + P``): its source is outside the chain,
    which folds away only the states it makes it in."""
    names = {x.name for x in inputs}
    given = {a.name for f in forms if f["any"] and not f.get("amount")
             for a in [Agent._from_json(f["agent"])]} & names
    out = []
    for f in forms:
        a = Agent._from_json(f["agent"])
        if a.name in given and f["any"]:
            if f.get("amount") or not (_facets(a) or a.bound_conditions):
                continue
            f = {**f, "any": False}
        out.append(f)
    return out


def _own_catalyst(read: tuple[Statement, ...], c: Agent) -> bool:
    """Whether input ``c`` of a chain, as ``read`` (:func:`_as_read`), is a folded row's subject
    and the last row's own catalyst, its folded states stripped: read as that alone, it carries
    nothing. Not a self-modification's: it acts on the molecule it changes, as a move does."""
    from .constraints import _subject

    return all(any((s := _subject(x)) is not None and _form(s) == _form(c) for x in some)
               for some in (read[-1:], [x for x in read[:-1]
                                        if not isinstance(x, SelfModification)]))


def _standing(over: tuple[Statement, ...], rows: list[str]) -> set[str]:
    """The molecules standing for the last row's catalyst, folded away: the inputs of the rows
    making it (RAF of RAF -> MEK -> ERK; none where no row of ``over`` makes it)."""
    from .constraints import _subject

    if (own := _subject(over[-1])) is None:
        return set()
    found = [c for _, c in _inputs(over, tuple(_as_read(s, over[:-1]) for s in over),
                                   {len(over) - 1}, rows) if c is not None]
    return {c.name for c in found if _form(c) != _form(own)}


def _target(over: tuple[Statement, ...], k: int, member: Agent) -> bool:
    """Whether another row of ``over`` reads ``member`` of row ``k``'s binding free of the rest of
    it (RAF of `sorafenib binds RAF`, read as ``RAF{~sorafenib}``): what the binding acts on, while
    it has another molecule to act by (not S of `S binds S`). Of two read free of each other, the
    one the last row names."""
    def asked(m: Agent) -> bool:
        others = [x.name for x in over[k].members]
        others.remove(m.name)
        return any(not b.is_bound and b.agent.name in others for j, s in enumerate(over) if j != k
                   for a in named_agents(s) if a.name == m.name for b in a.bound_conditions)

    last = {a.name for a in over[-1].real_agent_list()}
    return asked(member) and any(
        not asked(m) or member.name in last and m.name not in last
        for m in over[k].members if m.name != member.name)


def _form(agent: Agent) -> tuple:
    """``agent`` as one input of a chain: its name and the states and partners it is written with,
    so ``D{pS10}`` and ``D`` are two."""
    return (agent.name, tuple(sorted(_facets(agent).items())),
            tuple(sorted((b.agent.name, b.is_bound) for b in agent.bound_conditions)))


def _way(a: Statement, agents, starts: dict | None = None) -> int | None:
    """Which way ``a`` moves the ``agents`` a row takes or is driven by: up where in a form ``a``
    makes (a binding: written bound to a partner, its own name only in a homodimer), down where in
    one it starts from or removes (free of one); ``None`` where both, 0 where neither."""
    from .statements import taken_and_made

    if isinstance(a, Complex):
        names = [m.name for m in a.members]
        bonds = [bc.is_bound for x in agents if x.name in names for bc in x.bound_conditions
                 if bc.agent.name in names and names.count(bc.agent.name) > (bc.agent.name == x.name)]
        up, down = any(bonds), not all(bonds)
    else:
        taken, given = taken_and_made(a)
        up = any(_compatible(m, x, set()) and (any(t.name == m.name for t in taken)
                                                 or _new_may_be(m, x, starts))
                 for x in agents for m, e in given if e > 0 and m.name == x.name)
        down = any(_compatible(t, x, set()) for x in agents
                   for t in [*taken, *(m for m, e in given if e < 0)] if t.name == x.name)
    return None if up and down else up - down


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
    for key in keys:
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


def _refuse_idle(over: tuple[Statement, ...], rows: list[str]) -> None:
    """Refuse a row that changes nothing: folded, it would bring in an input with no effect of its
    own."""
    if idle := [rows[i] for i, s in enumerate(over)
                if not isinstance(s, (*_CONTROL, Complex)) and not _changes(s)]:
        raise MechanismError(
            f"binding {JOIN.join(rows)!r}: {'rows' if len(idle) > 1 else 'row'} "
            f"{', '.join(map(repr, idle))} {'change' if len(idle) > 1 else 'changes'} nothing: "
            "folded, it would bring in an input with no effect of its own, and a chain ends in a "
            "reaction: bind it apart"
        )


def _refuse_twin(over: tuple[Statement, ...], rows: list[str]) -> None:
    """Refuse a conversion of a chain written with a molecule alike on both sides
    (`E{pS1} + S -> E{pS1} + P`): a chain composes the steps feeding what a row takes, and folds
    the steps changing its catalyst away, which ``by`` writes."""

    for row, stmt in zip(rows, over):
        if isinstance(stmt, Conversion) and (twin := next(
                (a for a in stmt.obj_from or [] for b in stmt.obj_to or [] if _form(a) == _form(b)),
                None)):
            said = _agent_said(twin)
            raise MechanismError(
                f"binding {JOIN.join(rows)!r}: row {row!r} takes and gives back `{said}` alike, its "
                f"catalyst: write it as one (`... by {said}`), so the chain reads it as the "
                "catalyst it is"
            )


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


def _refuse_catalyst_reacting(over: tuple[Statement, ...], rows: list[str],
                              composed: Composed | None, steps: set[int]) -> None:
    """Refuse a chain whose steps compose into a reaction taking or making the catalyst of its last
    row or of a step (`E + S -> ES`, `ES -> E + P` before `P -> Q by E`; `Y -> B + E` before `B ->
    D by E`; `S -> M by E{pS1}` before `M + E -> B`; `K -> E by K` before `E -> B`): one molecule
    in two roles."""
    from .constraints import _subject
    from .statements import taken_and_made

    def may_be(a: Agent, c: Agent, taken: list[Agent]) -> bool:
        """Whether ``a``, beside ``taken``, may be the catalyst ``c``: made new, in the states it
        starts in (:func:`_new_may_be`)."""
        return (_compatible(a, c, set()) if any(t.name == a.name for t in taken)
                else _new_may_be(a, c, starts))

    if composed is None:
        return
    starts = _start_locations(over)
    made = [a for a, e in composed.makes if e > 0]
    for j in [*sorted(steps), len(over) - 1]:
        c = _subject(over[j])
        if c is None or isinstance(over[j], SelfModification):
            continue
        taken, given = taken_and_made(over[j])
        own = [a for a, e in given if e > 0 and a.name == c.name]
        if j != len(over) - 1 and own:
            # One making its catalyst (`A increases A`) drives itself: a loop, refused as one; in
            # another form (`X -> B + E{-pS1} by E{pS1}`, `X -> B + E` made new unmodified), it
            # folds the catalyst out with what it makes.
            if (new := next((a for a in own if not may_be(a, c, taken)), None)) is None:
                continue
            raise MechanismError(
                f"binding {JOIN.join(rows)!r}: row {rows[j]!r} makes `{_agent_said(new)}` by "
                f"`{_agent_said(c)}`, a molecule of its catalyst's: one molecule in two roles, "
                "which a rate cannot tell apart. Write the catalyst used up (`" + " + ".join(
                    map(_agent_said, [c, *taken])) + " -> " + " + ".join(
                    _agent_said(a) for a, e in given if e > 0) + "`), or bind the rows apart")
        # A form apart from the catalyst's (E{-pS1} beside E{pS1}) is another species, which a rate
        # reads apart.
        if not (both := [x for x in [*composed.takes, *made]
                         if x.name == c.name and may_be(x, c, composed.takes)]):
            continue
        raise MechanismError(
            f"binding {JOIN.join(rows)!r}: its steps compose into a reaction "
            f"{'taking' if both[0] in composed.takes else 'making'} {c.name}, the catalyst of row "
            f"{rows[j]!r}, one molecule in two roles, which a rate cannot tell apart: bind the "
            "rows apart"
        )


def _refuse_fed_catalyst(over: tuple[Statement, ...], rows: list[str], steps: set[int]) -> None:
    """Refuse a step, or a binding, making what other rows of the reaction take and give back
    alike, its catalyst (``K phosphorylates E at S1`` or ``CALM binds E`` before ``E{pS1} + S ->
    ES``, ``ES -> E{pS1} + P``): a chain folds the row making a catalyst away, as it does under
    ``by``."""
    from .statements import taken_and_made

    def making(s: Statement) -> list[tuple[Agent, int]]:
        if not isinstance(s, Complex):
            return taken_and_made(s)[1]
        bound = [deepcopy(m) for m in s.members]
        for m, side in zip(s.members, bound):
            side.bound_conditions += [BoundCondition(Agent(o.name)) for o in s.members
                                      if o is not m]
        return [(m, 1) for m in bound]

    on = [*sorted(steps), len(over) - 1]
    sides = [taken_and_made(s) for s in over]

    def after(js: list[int]) -> set[int]:
        """The rows of ``on`` taking what rows ``js`` make, and what those make in turn."""
        out, todo = set(), list(js)
        while todo:
            made = {y.name for y, f in sides[todo.pop()][1] if f > 0}
            new = {j for j in on if any(x.name in made for x in sides[j][0])} - out
            out |= new
            todo += new
        return out

    for i in sorted(steps | {i for i in range(len(over) - 1) if isinstance(over[i], Complex)}):
        for a in (a for a, e in making(over[i]) if e > 0):
            takes = [j for j in on if j != i and any(
                x.name == a.name and _compatible(x, a, set()) for x in taken_and_made(over[j])[0])]
            gives = [j for j in after(takes) if j not in (i, *takes) and any(
                y.name == a.name and any(
                    _form(x) == _form(y) for h in takes for x in taken_and_made(over[h])[0])
                for y, f in taken_and_made(over[j])[1] if f > 0)]
            if takes and gives:
                said = _agent_said(a)
                raise MechanismError(
                    f"binding {JOIN.join(rows)!r}: row {rows[i]!r} makes `{said}`, which rows "
                    f"{', '.join(repr(rows[j]) for j in sorted({*takes, *gives}))} take and give "
                    "back alike, the catalyst of the reaction they compose into: a chain folds "
                    f"the row making a catalyst away, which reads those steps as one conversion "
                    f"`... by {said}`: write them so, or bind "
                    # Apart, the steps would compose a reaction taking the complex.
                    + ("the rows" if isinstance(over[i], Complex) else f"row {rows[i]!r}")
                    + " apart"
                )


def _refuse_reversed(over: tuple[Statement, ...], rows: list[str]) -> None:
    """Refuse two rows of a chain before its last each the other's way back with no subject (`CA
    moves from endoplasmic_reticulum to cytoplasm` and back), which folded leave constants alone
    setting how much each form holds. Steps going round are refused as a loop
    (:func:`_refuse_unbalanced`); a way back beside a step (PP's `SP -> S` beside K's `S -> SP`
    before `SP is degraded`) is signed as a phosphatase beside its kinase is."""
    from .constraints import _subject

    starts = _start_locations(over)
    for i, j in [(i, j) for i in range(len(over) - 1) for j in range(i + 1, len(over) - 1)]:
        reverses = _reverses(over[i], over[j], starts)
        if not (reverses or _undoes(over[i], over[j]) and _undoes(over[j], over[i])):
            continue
        if _subject(over[i]) is None and _subject(over[j]) is None:
            raise MechanismError(
                f"binding {JOIN.join(rows)!r}: rows {rows[i]!r} and {rows[j]!r} are each other's "
                "way back, and neither has a subject: folded, constants alone would set how much "
                "each form holds, which no rate reads: bind the rows apart"
            )


def _refuse_near_reversed(over: tuple[Statement, ...], rows: list[str]) -> None:
    """Refuse two catalysed conversions of a chain each the other's way back but for molecules only
    one writes (PFK's `F6P + ATP -> F16BP + ADP` beside FBP1's `F16BP -> F6P`): composed, they
    are a cycle using those up (an ATPase), signed beside, a way back; the rows do not say which.
    Uncatalysed rows compose as written (`E + S -> ES`, `ES -> E + P`)."""
    from .constraints import _subject

    def apart(xs: list[Agent], ys: list[Agent]) -> tuple[list[Agent], list[Agent]]:
        """``xs`` and ``ys`` each without what pairs off with the other, one to one."""
        ys = list(ys)
        left = []
        for x in xs:
            k = next((k for k, y in enumerate(ys) if _alike(x, y, starts)), None)
            left.append(x) if k is None else ys.pop(k)
        return left, ys

    def said(xs: list[Agent]) -> str:
        return " + ".join(map(_agent_said, xs))

    starts = _start_locations(over)
    for i, j in [(i, j) for i in range(len(over)) for j in range(i + 1, len(over))]:
        if _subject(over[i]) is None or _subject(over[j]) is None or (
                a := _turned_over(over[i])) is None or (b := _turned_over(over[j])) is None:
            continue
        (ta, mb), (ma, tb) = apart(a[0], b[1]), apart(a[1], b[0])
        if len(ta) < len(a[0]) and len(ma) < len(a[1]) and (extra := [*ta, *ma, *tb, *mb]):
            # Extra molecules on one row only: that row, written as the other's way back.
            k, o = (i, (j, b)) if not tb + mb else (j, (i, a)) if not ta + ma else (None, None)
            raise MechanismError(
                f"binding {JOIN.join(rows)!r}: rows {rows[i]!r} and {rows[j]!r} are each other's "
                "way back but for " + ", ".join(dict.fromkeys(
                    f"`{_agent_said(x)}`" for x in extra)) + ": a rate cannot tell a way back "
                "from a cycle using them up. " + (
                    "Bind the rows apart" if k is None else
                    f"Write row {rows[k]!r} as the way back of row {rows[o[0]]!r} (`"
                    f"{said(o[1][1])} -> {said(o[1][0])} by {_agent_said(_subject(over[k]))}`), "
                    "or bind the rows apart")
            )


def _turned_over(stmt: Statement) -> tuple[list[Agent], list[Agent]] | None:
    """What ``stmt`` takes and makes, but a control row, or one taking or making nothing."""
    from .statements import taken_and_made

    taken, given = taken_and_made(stmt)
    made = [x for x, e in given if e > 0]
    return None if isinstance(stmt, _CONTROL) or not taken or not made else (taken, made)


def _reverses(a: Statement, b: Statement, starts: dict[str, str]) -> bool:
    """Whether conversion ``a`` makes what ``b`` takes from what ``b`` makes, molecules into others
    or a complex into its members (`ES -> E + S` of `E + S -> ES`, `A{!B} -> A + B` of `A + B ->
    A{!B}`), one to one, each the form of the other (:func:`_alike`; `PIP3 -> PIP2{@membrane}` of
    `PIP2 -> PIP3`, PIP2 placed nowhere else; not `ES -> E + S{pS1}`). A state turned on one
    molecule is a removal (:func:`_undoes`)."""

    def sides(s: Statement) -> tuple[list[Agent], list[Agent]] | None:
        return None if (x := _turned_over(s)) is None or Counter(a.name for a in x[0]) == Counter(
            a.name for a in x[1]) else x

    return (x := sides(a)) is not None and (y := sides(b)) is not None and all(
        _one_to_one(xs, ys, starts) for xs, ys in ((x[0], y[1]), (x[1], y[0])))


def _twins(a: Statement, b: Statement, starts: dict[str, str]) -> bool:
    """Whether conversions ``a`` and ``b`` take and make the same, one to one, each the form of the
    other (:func:`_alike`), by whatever catalyst: two isozymes (`GLC -> G6P` by HK1 and by HK2)."""
    return (x := _turned_over(a)) is not None and (y := _turned_over(b)) is not None and all(
        _one_to_one(xs, ys, starts) for xs, ys in zip(x, y))


def _one_to_one(xs: list[Agent], ys: list[Agent], starts: dict[str, str]) -> bool:
    """Whether ``xs`` and ``ys`` pair off one to one, each the form of the other
    (:func:`_alike`)."""
    return len(xs) == len(ys) and any(all(map(partial(_alike, starts=starts), xs, p))
                                      for p in permutations(ys))


def _alike(x: Agent, y: Agent, starts: dict[str, str]) -> bool:
    """Whether ``x`` and ``y`` are one form, each state they leave unwritten the one a molecule
    starts in: unmodified, inactive, wild type, free, where ``starts`` places it
    (:func:`_start_locations`)."""
    fx, fy = (({("location",): starts[a.name]} if a.name in starts else {}) | _facets(a) | {
        ("bond", _n(bc.agent.name)): bc.is_bound for bc in a.bound_conditions} for a in (x, y))
    return x.name == y.name and all(
        fx.get(k, False) == fy.get(k, False) for k in fx.keys() | fy.keys())


def _refuse_unspelt(over: tuple[Statement, ...], rows: list[str]) -> None:
    """Refuse a row of a joint binding leaving unwritten a state the binding turns: one turning a
    state or partner on a molecule it makes back writes it on what it takes (`A{-pS1} -> A{pS1}`,
    `EGF + EGFR{~EGF} -> EGFR{!EGF}`; not `A -> A{pS1}`), and one using a molecule up writes each
    state another row makes it in (`A{-pS1} -> X by P` beside `X -> A{pS1} by K`; what a control
    row turns apart): its rule would take the molecule in any state, the binding's own products
    too. A row keeping a state it leaves unwritten (`K phosphorylates S at S1`, S's T2) or making
    nothing back (`S is degraded`) takes it in any."""
    from .statements import taken_and_made

    def away(a: Agent) -> set[tuple]:
        """The states ``a`` is written in away from the one it starts in: modified, active,
        mutated, placed, bound."""
        return {k for k, v in _facets(a).items() if v is not False} | {
            ("bond", b.agent.name) for b in a.bound_conditions if b.is_bound}

    starts = _start_locations(over)
    for i, stmt in enumerate(over):
        if isinstance(stmt, (*_CONTROL, Complex)):
            continue
        taken, given = taken_and_made(stmt)
        made = [x for x, e in given if e > 0]
        for t in taken if made else []:
            spelt = set(_facets(t)) | {("bond", b.agent.name) for b in t.bound_conditions}
            by = [(i, m) for m in made if m.name == t.name] or [
                (j, m) for j, o in enumerate(over) if j != i and not isinstance(o, _CONTROL)
                for m, e in taken_and_made(o)[1] if e > 0 and m.name == t.name]
            if not (by := [(j, m) for j, m in by if away(m) - spelt]):
                continue
            j, m = by[0]
            need = away(m) - spelt
            loc = starts.get(t.name)
            start = _started(t, {k for k in need if k[0] in ("mod", "activity", "location")},
                             {("location",): loc})
            start.bound_conditions += [BoundCondition(Agent(k[1]), False)
                                       for k in sorted(need) if k[0] == "bond"]
            said = (f"row {rows[i]!r} turns `{_agent_said(t)}` into `{_agent_said(m)}`" if j == i
                    else f"row {rows[i]!r} takes `{_agent_said(t)}`, and row {rows[j]!r} makes "
                         f"`{_agent_said(m)}`")
            raise MechanismError(
                f"binding {JOIN.join(rows)!r}: {said}: row {rows[i]!r} leaves unwritten the state "
                f"it takes {t.name} in, so its rule takes {t.name} in any, `{_agent_said(m)}` "
                "too. " + (
                    "No spelling takes the wild type: bind the rows apart"
                    if any(k[0] == "mut" for k in need) else
                    "Write where it comes from, or bind the rows apart"
                    if ("location",) in need and (loc is None or j == i and loc == _facets(m).get(
                        ("location",)))
                    else f"Write it (`{_agent_said(start)}`), or bind the rows apart")
            )


def _half_written(stmt: Statement) -> tuple[Agent, Agent, set] | None:
    """A molecule a conversion or a transition takes and makes under one name, the product leaving
    unwritten a state or partner the taken one writes (`S{pS1} -> S{pT2}`): taken, made and what
    is left out."""
    from .statements import taken_and_made

    if not isinstance(stmt, (Conversion, PopulationTransition)):
        return None
    def partners(a: Agent) -> set[tuple]:
        return {("bond", bc.agent.name) for bc in a.bound_conditions}

    taken, given = taken_and_made(stmt)
    # A partner it makes too it lets go of (`A{!B} -> A + B`).
    freed = {("bond", m.name) for m, e in given if e > 0}
    for t in taken:
        for m in (m for m, e in given if e > 0):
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
                    BoundCondition(Agent(bc.agent.name), False) for bc in bonds)]
            raise MechanismError(
                f"row {row!r} turns `{_agent_said(taken)}` into `{_agent_said(made)}`, which "
                f"leaves unwritten {len(left)} state(s) or partner(s) the taken form writes: a "
                "conversion "
                "makes its product new, so write each of them on the product, in the state it is "
                f"made in (`{_agent_said(kept)}`"
                + (", made new)" if fresh else " where they stay as they were)")
            )


def _refuse_one_molecule(over: tuple[Statement, ...], rows: list[str]) -> None:
    """Refuse a row changing or turning a molecule folded with a row whose catalyst is also what
    it takes or makes, one molecule acting on another of its kind (`MEK phosphorylates MEK at
    S222`, `A -> B by A{pS1}`, `B decreases B`, `C -> A by A`): a rate cannot tell which it
    changes. A self-modification acts on itself."""
    from .constraints import _subject
    from .statements import taken_and_made

    for j, row in enumerate(over):
        c = _subject(row)
        taken, given = taken_and_made(row)
        # Making it, the last row only: a step making its catalyst is a loop, refused as one.
        if c is None or isinstance(row, (SelfModification, *_CONTROL)) or not (
                does := "takes" if any(t.name == c.name for t in taken) else "makes" if (
                    j == len(over) - 1 and any(x.name == c.name for x, e in given if e > 0))
                else None):
            continue
        turned = [i for i, s in enumerate(over) if isinstance(s, _CONTROL) and i != j
                  and _object(s).name == c.name]
        changed = [i for i, s in enumerate(over) if not isinstance(s, _CONTROL) and i != j
                   and any(x.name == c.name for x in _changes(s))]
        if fed := [rows[i] for i in sorted(turned + changed)]:
            verb = "change" if changed else "turn"
            raise MechanismError(
                f"binding {JOIN.join(rows)!r}: row{'s' * (len(fed) > 1)} "
                f"{', '.join(map(repr, fed))} {verb}{'s' * (len(fed) == 1)} {c.name}, both "
                f"the catalyst and what row {rows[j]!r} {does}, which a rate cannot tell apart: "
                "bind the rows apart"
            )


def _off_default(model: pysb.Model, agent: Agent, bonds: set[frozenset[str]]) -> bool:
    """Whether ``agent`` is written in a state other than the one it starts in: modified,
    mutated, active, away from its default location, or bound other than by one of ``bonds``
    (pairs of names)."""
    loc = _made_new(model, Agent(agent.name)).get(("location",))
    return any(v is True for k, v in _facets(agent).items() if k[0] in ("mod", "activity")) or any(
        m.residue_to != m.residue_from for m in agent.mutations) or (
        bool(agent.location) and loc is not None and _n(agent.location) != _n(loc)
    ) or any(bc.is_bound and frozenset({_n(agent.name), _n(bc.agent.name)}) not in bonds
             for bc in agent.bound_conditions)


def _made_new(model: pysb.Model, agent: Agent) -> dict[tuple, object]:
    """The states ``agent``, made new or seeded, is in (:func:`_facets`): as written, else at its
    default location; unmodified and inactive, which no facet writes. Its location as the model
    names it (`plasma_membrane`, :func:`_modelled`)."""
    name = _n(agent.name)
    loc = default_state(model.monomers[name]).get("loc") if name in model.monomers.keys() else None
    return {**({("location",): loc} if loc else {}), **_modelled(agent)}


def _modelled(agent: Agent) -> dict[tuple, object]:
    """:func:`_facets`, the location as the model names it."""
    return {k: _n(v) if k == ("location",) else v for k, v in _facets(agent).items()}


def _forming(stmt: Statement) -> set[tuple]:
    """What ``stmt`` forms, each as ``(name, state, value)``: the states it turns a molecule to or
    makes it new in, the bonds it makes (not one it carries, as a move of ``M{!X}``)."""
    from .statements import taken_and_made

    taken, given = taken_and_made(stmt)
    out = {(n, k, v) for states in (_turns(stmt), _made_states(stmt)) for n, ks in states.items()
           for k, v in ks.items()}
    out |= {(m.name, ("bond", bc.agent.name), True) for m, e in given if e > 0
            for bc in m.bound_conditions if bc.is_bound and not any(
                t.name == m.name and any(b.is_bound and b.agent.name == bc.agent.name
                                         for b in t.bound_conditions) for t in taken)}
    if isinstance(stmt, Complex):
        out |= {(m.name, ("bond", o.name), True) for m in stmt.members for o in stmt.members
                if o is not m}
    return out


def _driving(stmt: Statement) -> list[Agent]:
    """What ``stmt`` takes or is driven by: its subject, and a control row's object, as written."""
    from .constraints import _subject
    from .statements import taken_and_made

    return [*taken_and_made(stmt)[0], *([_object(stmt)] if isinstance(stmt, _CONTROL) else []),
            *([c] if (c := _subject(stmt)) is not None else [])]


def _at_start(x: Agent, model: pysb.Model) -> set[tuple]:
    """The states ``x`` is written in (:func:`_facets`' keys) that its molecule starts in."""
    start = _made_new(model, Agent(x.name))
    return {k for k, v in _modelled(x).items()
            if v == start.get(k, False if k[0] in ("mod", "activity") else None)}


def _starts_as(over: tuple[Statement, ...], name: str, model: pysb.Model) -> list[Agent]:
    """What the rows of a chain ``over`` take or are driven by of the molecule ``name``, each in
    the states it starts in and free of the partners it is written free of, but the states another
    row forms: what a seed of it, replacing that start, must leave them (:func:`_needs` has the
    states it does not start in)."""
    out = []
    for i, stmt in enumerate(over):
        formed = {key for j, s in enumerate(over) if j != i for key in _forming(s)}
        for x in _driving(stmt):
            if _n(x.name) == name:
                out.append(_with_facets(Agent(x.name), x, {
                    k for k in _at_start(x, model) if (x.name, k, _facets(x)[k]) not in formed}))
                out[-1].bound_conditions = [bc for bc in x.bound_conditions if not bc.is_bound]
    return out


def _wanted(stmt: Statement, model: pysb.Model) -> list[tuple[Agent, set[tuple]]]:
    """What ``stmt`` takes or is driven by in a state it does not start in, or bound to a partner,
    each agent with those states and bonds (:func:`_forming`'s keys): its subject as written, a
    control row's object as written too, not the activity it turns, read in the form INDRA's
    ``MechLinker`` requires (`D inhibits RAF` takes RAF active)."""
    own = {_turn(stmt)[1]} if isinstance(stmt, _CONTROL) else set()
    out = []
    for x in _driving(stmt):
        keys = {(x.name, k, v) for k, v in _facets(x).items() if k not in own | _at_start(x, model)}
        keys |= {(x.name, ("bond", bc.agent.name), True) for bc in x.bound_conditions
                 if bc.is_bound}
        if keys:
            out.append((x, keys))
    return out


def _needs(over: tuple[Statement, ...], i: int, rows: list[str], model: pysb.Model,
           beside: set[int] = frozenset()) -> list[dict]:
    """What row ``i`` of a chain, folded, takes in a state it does not start in, or bound to a
    partner (:func:`_wanted`), that no other row forms (:func:`_forming`) but the rows folded
    ``beside`` it, which form nothing once folded, named (``by``; a kinase folded into its
    phosphatase's rate) (:attr:`Emission.folded_forms`), each state and bond on its own, as rows
    of their own may make them (AKT{pT308, pS473} by two kinases): unless formed or seeded it
    would never fire, which folded no rule shows. Rows forming what each other take, which
    nothing starts, are :func:`refuse_unfolded`'s. A control row takes its object in the state it
    turns it from (an inhibition, RAF active), wanted where it does not start so and only a row
    beside it forms that."""
    forming = set().union(*(_forming(s) for j, s in enumerate(over) if j != i and j not in beside))
    wanted = {key: x for x, keys in _wanted(over[i], model) for key in sorted(keys, key=repr)
              if key not in forming}
    if isinstance(over[i], _CONTROL):
        name, k, v = _turn(over[i])
        key = (name, k, not v)
        start = _made_new(model, Agent(name)).get(k, False if k[0] in ("mod", "activity") else None)
        if key not in forming and start != (not v) and any(
                key in _forming(over[j]) for j in beside):
            wanted[key] = deepcopy(_object(over[i]))
            wanted[key].activity = ActivityCondition(k[1], not v)
    return [{"agent": _in_state(x, key).to_json(), "any": False, "need": rows[i]} | (
        {"by": by} if (by := [rows[j] for j in sorted(beside) if key in _forming(over[j])]) else {})
            for key, x in wanted.items()]


def _in_state(x: Agent, key: tuple) -> Agent:
    """``x`` in the one state, or bound to the one partner, ``key`` (:func:`_forming`) names."""
    return Agent(x.name, bound_conditions=[BoundCondition(Agent(key[1][1]))]) if key[1][
        0] == "bond" else _with_facets(Agent(x.name), x, {key[1]})


def _unstarted(over: tuple[Statement, ...], met, model: pysb.Model
               ) -> tuple[int, Agent, list[int]] | None:
    """A row of a chain ``over`` that never fires: what it takes or is driven by (:func:`_wanted`)
    formed only by rows that never fire in turn (rows feeding each other's catalysts), not ``met``
    (a seed, a rule outside) either: the row, that form, and the rows forming it. A form no row
    forms is :func:`_needs`'s."""
    forming = [_forming(s) for s in over]
    wants = [[(x, key) for x, keys in _wanted(s, model) for key in keys] for s in over]

    def formers(key: tuple, j: int) -> list[int]:
        return [h for h in range(len(over)) if h != j and key in forming[h]]

    def fed(j: int, x: Agent, key: tuple, fires: set[int]) -> bool:
        return not (by := formers(key, j)) or bool(set(by) & fires) or met(_in_state(x, key))

    fires: set[int] = set()
    while grew := {j for j in set(range(len(over))) - fires
                   if all(fed(j, x, key, fires) for x, key in wants[j])}:
        fires |= grew
    return next(((j, _in_state(x, key), formers(key, j)) for j in range(len(over) - 1)
                 if j not in fires for x, key in wants[j] if not fed(j, x, key, fires)), None)


def _steps(over: tuple[Statement, ...], links: dict, signs: tuple[frozenset[int], ...]) -> set[int]:
    """The rows of a chain ``over`` composing into its last row's reaction: each feeding the last or
    another such row what it takes, in the form it takes it (``links``, :func:`_chain_links`). Not
    a control row, a binding, or one driving the last only down (``signs``: LATS1's phosphorylation
    of the YAP1 14-3-3 keeps from moving) but by feeding a row that undoes it."""
    end = len(over) - 1
    steps = {end}
    while grew := {i for i in set(range(end)) - steps
                   if not isinstance(over[i], (*_CONTROL, Complex))
                   and (signs[i] != {-1} or _undoes(over[end], over[i]))
                   and any("takes" in links[(i, j)] for j in steps if j != i)}:
        steps |= grew
    return steps - {end}


def _compose(
    over: tuple[Statement, ...], out: tuple[Statement, ...], links: dict, rows: list[str],
    model: pysb.Model, signs: tuple[frozenset[int], ...], steps: set[int],
) -> tuple[Composed | None, list[dict]]:
    """The one reaction the last statement composes into with the ``steps`` (:func:`_steps`) feeding
    what it takes (``A -> B`` and ``B -> C`` into ``A -> C``; T185 then Y187 into one double
    phosphorylation), ``None`` where none feeds it; and the forms folded away
    (:attr:`Emission.folded_forms`). Refused: a row feeding the reaction twice, two rows making
    what it takes once, a complex, and steps that undo each other."""
    from .constraints import _subject
    from .statements import taken_and_made

    made_new = partial(_made_new, model)
    starts = _start_locations(over)

    key, end = JOIN.join(rows), len(over) - 1
    takes, makes = (list(deepcopy(x)) for x in taken_and_made(out[end]))
    first, then = taken_and_made(over[end])  # as written: what it changes of its own
    first, then = {x.name: x for x in first}, {x.name: x for x, e in then if e > 0}
    forms: list[dict] = []
    fed: dict[str, str] = {}  # each agent a row was composed in for, by name: that row
    # Each molecule made new from another, in the states it is made in, none a step before gave it.
    remade = {x.name for x, e in makes if e > 0} - {x.name for x in takes}
    # A binding composes into nothing, so it reads the reaction as every step composes it.
    for i in sorted(reversed(_causal(links, over)[:-1]), key=lambda i: isinstance(over[i], Complex)):
        forms += _needs(over, i, rows, model)
        # A way back (PTEN's `PIP3 -> PIP2` beside `PIP2 -> PIP3`) takes and makes what the row
        # it turns back makes and takes, so folds nothing away.
        if isinstance(over[i], _CONTROL) or _reverses(over[i], over[end], starts) or (
                signs[i] == {-1} and any(_reverses(over[i], over[k], starts)
                                         for k in range(end) if k != i)):
            continue
        # As the chain reads it: without the states its control rows make (:func:`_without_made`).
        taken, given = taken_and_made(out[i])
        made = [a for a, effect in given if effect > 0]
        feeds = any("takes" in links.get((i, j), ()) for j in _after(links, i))
        # A binding of the last row's own enzyme (a ligand-induced autophosphorylation), or of
        # what it takes free of the partner (IkB holding NF-kB back), folds as a catalyst's does;
        # of anything else it takes, it would compose.
        enzyme = getattr(_subject(over[end]), "name", None)
        names = {m.name for m in over[i].members} if isinstance(over[i], Complex) else set()
        # Bound as written (the reaction as read has the bonds a binding forms stripped), free of
        # the partner as composed (a move of NF-kB free of IkB composed into the last row).
        written = [*first.values(), *(x for j in steps for x in taken_and_made(over[j])[0])]
        if feeds and names and (bound := [m for m in over[i].members if m.name != enzyme and (
                any(x.name == m.name and any(bc.is_bound and bc.agent.name in names
                                             for bc in x.bound_conditions) for x in written)
                or any(x.name == m.name and not any(not bc.is_bound and bc.agent.name in names
                                                    for bc in x.bound_conditions) for x in takes))]):
            raise MechanismError(
                f"binding {key!r}: row {rows[i]!r} binds `{_agent_said(bound[0])}`, which the "
                "chain's last row takes, and a rate composes no binding: bind the row apart"
            )
        into = [a for a in made if i in steps and any(x.name == a.name for x in takes)]
        # Another way to what a step composed before makes (HK2's `GLC -> G6P` beside HK1's):
        # whether both are one reaction, the ways through say (:func:`_refuse_unbalanced`).
        if not into and i in steps and any(a.name in fed for a in made):
            continue
        if not into and not any(links.get((i, j)) for j in _after(links, i)):
            # Driving no row on, it acts beside the last (a phosphatase, a second source): what it
            # alone makes is made nowhere, what it alone uses up no longer lost.
            forms += [{"agent": a.to_json(), "any": True, "beside": True} for a in made
                      if not names and not any(x.name == a.name for x in taken)]
            forms += [{"agent": x.to_json(), "any": True, "amount": True} for x in taken
                      if not names and not any(a.name == x.name for a in made)]
            continue
        if not into:  # it changes a catalyst, folded away with what it makes and what it uses up
            if isinstance(out[i], Complex):  # the complex, seen from each member
                made = [deepcopy(m) for m in out[i].members]
                for m, side in zip(out[i].members, made):
                    side.bound_conditions += [BoundCondition(deepcopy(o)) for o in out[i].members
                                              if o is not m]
            forms += [{"agent": a.to_json(), "any": not any(x.name == a.name for x in taken)}
                      for a in made]
            forms += [{"agent": x.to_json(), "any": True, "amount": True} for x in taken
                      if not any(a.name == x.name for a in made)]
            continue
        after = into[0]
        at = [k for k, x in enumerate(takes) if x.name == after.name]
        before = next((x for x in taken if x.name == after.name), None)

        def fits(x: Agent) -> bool:
            """Whether the step's ``after`` can be ``x``: made new, in every state ``x`` writes."""
            if before is not None:
                return _compatible(after, x, set())
            new = made_new(after)
            return all(new.get(f, False if f[0] in ("mod", "activity") else None) == v
                       for f, v in _modelled(x).items())

        # Two forms of its name the last steps take: the one it can be (A{pS1}, not A{pT2}).
        if len(at) > 1 and len(one := [k for k in at if fits(takes[k])]) == 1:
            at = one
        if len(into) > 1 or len(at) > 1:
            raise MechanismError(
                f"binding {key!r}: row {rows[i]!r} makes `{_agent_said(after)}`, which the "
                "chain's last steps take "
                + ("with what else it makes" if len(into) > 1 else "twice")
                + ", so which molecule it feeds is no rate's to guess: bind the row apart"
            )
        k = at[0]
        if any(bc.is_bound for bc in [*takes[k].bound_conditions, *after.bound_conditions]):
            raise MechanismError(
                f"binding {key!r}: row {rows[i]!r} makes `{_agent_said(after)}` for the chain's "
                f"last steps, which take `{_agent_said(takes[k])}`: its conversions compose into a "
                "reaction that takes or makes a complex, which a rate composes no binding into: "
                "bind the rows apart"
            )
        if before is None:
            forms.append({"agent": takes[k].to_json(), "any": True, "fed": True})
            fed[after.name] = rows[i]
            # The composite makes it in the states the step makes it in, but those it changes.
            if (back := next((m for m, (x, e) in enumerate(makes) if e > 0
                              and x.name == after.name), None)) is not None:
                own = _changed(takes[k], makes[back][0])
                makes[back] = (_with_facets(makes[back][0], after, set(_facets(after)) - own),
                               makes[back][1])
            del takes[k]
            remade |= {x.name for x, e in given if e > 0 and x is not after} - {
                t.name for t in taken}
            takes += deepcopy(taken)
            # What the last steps take away, they now take from what this row took.
            makes = [m for m in makes if not (m[1] < 0 and m[0].name == after.name)] + [
                (deepcopy(t), -1) for t in taken
                if any(e < 0 and x.name == after.name for x, e in makes)
            ] + [(deepcopy(x), effect) for x, effect in given if x is not after]
            continue
        changed = _changed(before, after)
        if changed:
            forms.append({"agent": _with_facets(takes[k], after, changed).to_json(), "any": False})
        # What else the step takes and makes, the composite takes and makes too.
        remade |= {x.name for x, e in given if e > 0} - {x.name for x in taken}
        takes += [deepcopy(x) for x in taken if x is not before]
        makes += [(deepcopy(x), effect) for x, effect in given if x is not after]
        # The composite takes the molecule as the step does, every state it writes kept on.
        kept = changed | set(_facets(before))
        back = next((m for m, (x, e) in enumerate(makes) if e > 0 and x.name == after.name), None)
        # A molecule holds one activity: the step's kept would write over the last steps'.
        theirs = {f[1] for a in [takes[k], *([makes[back][0]] if back is not None else [])]
                  for f in _facets(a) if f[0] == "activity"}
        if (mine := {f[1] for f in kept if f[0] == "activity"}) and theirs and mine != theirs:
            raise MechanismError(
                f"binding {key!r}: row {rows[i]!r} writes {after.name}'s {sorted(mine)[0]!r} "
                f"activity and the chain's last steps its {sorted(theirs)[0]!r} activity, two "
                "activities one molecule of a composed reaction cannot hold: write them alike, or "
                "bind the rows apart"
            )
        if back is not None:
            own = _changed(takes[k], makes[back][0]) | _changed(
                first.get(after.name, takes[k]), then.get(after.name, makes[back][0]))
            if after.name in remade:  # another molecule: as one made new starts
                own |= set(_facets(makes[back][0]))
                after = _started(after, kept - own, made_new(makes[back][0]))
            makes[back] = (_with_facets(makes[back][0], after, kept - own), makes[back][1])
        takes[k] = _with_facets(takes[k], before, kept)
        # ...and bound to or free of what the step takes it bound to or free of (NFKB{~IKB}).
        for agent in [takes[k], *([makes[back][0]] if back is not None else [])]:
            agent.bound_conditions += [deepcopy(bc) for bc in before.bound_conditions if all(
                bc.agent.name != x.agent.name for x in agent.bound_conditions)]
    # A made agent the reaction still takes or makes in some form folds away only the form the
    # last steps took it in; one it takes or makes loses no amount. What only a row folded beside
    # the last row forms, no rule forms: a control row turning back what the last row turns too
    # (a GEF beside its GAP).
    forms += _needs(over, end, rows, model, {
        i for i in range(end) if i not in steps and (isinstance(over[i], _CONTROL) and _puts_back(
            over[i], over[end]) or not isinstance(over[i], _CONTROL)
            and not any(links.get((i, j)) for j in _after(links, i)))})
    left = {a.name for a in [*takes, *(x for x, _ in makes)]}
    forms = [
        f for f in (
            ({"agent": f["agent"], "any": False} if name in left
             else {"agent": Agent(name).to_json(), "any": True}) if f.get("fed") else f
            for f in forms for name in [Agent._from_json(f["agent"]).name]
        )
        if not ((f.get("amount") or f.get("beside")) and Agent._from_json(f["agent"]).name in left)
    ]
    if not steps:
        return None, forms
    # A molecule made new beside those of its name the reaction takes starts where each is
    # written (A of `A{pS1} + A{pT2} -> B`, `B -> A`: dephosphorylated at both), free of each
    # partner they write (E of `E{~I} + S -> ES`, `ES -> E + P`), a mutant as it was (R of
    # `R{mut:V600E} -> RI`, `RI -> R + L`).
    for m, (x, e) in enumerate(makes):
        if e <= 0 or x.name not in remade:
            continue
        same = [t for t in takes if t.name == x.name]
        written = set().union(*map(_facets, same)) - set(_facets(x))
        x = _started(x, written, made_new(x))
        if same and (muts := {k for k in written if k[0] == "mut"
                              and len({_facets(t).get(k) for t in same}) == 1}):
            x = _with_facets(x, same[0], muts)
        x.bound_conditions += [BoundCondition(Agent(n), False) for n in sorted(
            {bc.agent.name for t in same for bc in t.bound_conditions}
            - {bc.agent.name for bc in x.bound_conditions})]
        makes[m] = (x, e)
    if isinstance(over[end], Complex) or any(
        bc.is_bound for a in [*takes, *(x for x, _ in makes)] for bc in a.bound_conditions
    ):
        raise MechanismError(
            f"binding {key!r}: its conversions compose into a reaction that takes or makes a "
            "complex, which a rate composes no binding into: bind the rows apart"
        )

    # One given back as it is taken away is a catalyst (E of `E + S -> ES`, `ES -> E + P` before
    # `P is degraded`): taken and made, not taken away too.
    for x in [x for x, e in makes if e > 0]:
        if gone := next((m for m in makes if m[1] < 0 and _form(m[0]) == _form(x)), None):
            makes.remove(gone)
    return Composed(takes, makes), forms


def _started(agent: Agent, keys: set[tuple], new: dict[tuple, object]) -> Agent:
    """``agent`` with each state of ``keys`` as a molecule made new (``new``, :func:`_made_new`)
    starts in it."""
    out = _with_facets(agent, Agent(agent.name), keys)
    for key in keys:
        if key[0] == "mod":
            out.mods.append(ModCondition(*key[1:], new.get(key, False)))
        elif key[0] == "activity":
            out.activity = ActivityCondition(key[1], new.get(key, False))
        elif key[0] == "location":
            out.location = new.get(key)
    return out


def _in_complex(agent: Agent) -> list[str]:
    """The names in the complex ``agent`` is stated in: its own and each partner it is bound to."""
    return [agent.name, *(b.agent.name for b in agent.bound_conditions if b.is_bound)]


def _net(takes: list[Agent], makes: list[tuple[Agent, int]]) -> dict[str, int]:
    """A reaction's net change by name, every molecule of a complex in it: how many it makes, or,
    negative, takes away; one it only changes is not in it."""
    net = Counter(_n(name) for a, e in makes if e > 0 for name in _in_complex(a))
    net.subtract(_n(name) for a in takes for name in _in_complex(a))
    return {n: e for n, e in net.items() if e}


def _refuse_two_roles(key: str, over, read, rows: list[str], folded) -> None:
    """Refuse a row of ``folded`` (positions) acting, as ``read`` (:func:`_as_read`), as the last
    row's catalyst, the form folded away standing for the one it is made from: one molecule in two
    roles. Not a row changing that molecule itself (an autophosphorylation)."""
    from .constraints import _subject

    last = _subject(read[-1])
    if last is not None and (twin := [k for k in sorted(folded) if (
            c := _subject(read[k])) is not None and _form(c) == _form(last)
            and not any(x.name == c.name for x in _changes(read[k]))]):
        said = _agent_said(_subject(over[twin[0]]))
        raise MechanismError(
            f"binding {key!r}: row {rows[twin[0]]!r} acts as `{said}`, which the chain reads as "
            f"the catalyst of row {rows[-1]!r}, the form folded away standing for the one it is "
            "made from: one molecule in two roles, which a rate cannot tell apart. Bind the row "
            "apart, with the rows forming what it acts as"
        )


def _feeding(stmt: Statement, over: tuple[Statement, ...]) -> list[Agent]:
    """What row ``stmt`` of a chain ``over`` takes, without the states it puts back for another
    row (:func:`_without_made`): a phosphatase beside its kinase, an inhibitor beside an
    activator, acts on the substrate, not on the product as the other row makes it; a catalysed
    conversion back (PTEN's `PIP3 -> PIP2` beside `PIP2 -> PIP3`), on neither."""
    from .constraints import _subject
    from .statements import taken_and_made

    back = [o for o in over if o is not stmt and _puts_back(stmt, o)]
    made = {x.name for o in over if o is not stmt and _subject(stmt) is not None
            and _reverses(stmt, o, _start_locations(over)) for x, e in taken_and_made(o)[1]
            if e > 0}
    return [_without_made(x, back) for x in taken_and_made(stmt)[0] if x.name not in made]


def _puts_back(stmt: Statement, o: Statement) -> bool:
    """Whether ``stmt`` turns back what ``o`` changes: a step undoing it (:func:`_undoes`), or a
    control row turning a state ``o`` turns to another value (an inhibitor beside an activator)."""
    return _undoes(stmt, o) or isinstance(stmt, _CONTROL) and any(
        k in (t := _turns(o).get(n, {})) and t[k] != v
        for n, ks in _turns(stmt).items() for k, v in ks.items())


def _refuse_fed_back(key: str, feeding, takes, makes, own: Agent | None, last: Statement) -> None:
    """Refuse a chain ``feeding`` its reaction a form that reaction makes (``makes``) and does
    not take, but its own subject ``own``: its net rate holds its products absent (:mod:`regulation`),
    so no rate shows the sign the chain gives it. By form: ``S{pS1}`` is ``S``'s product.
    ``feeding`` pairs each form with the position of the row it drives the chain by."""

    def bonds(a: Agent) -> set[str]:
        return {b.agent.name for b in a.bound_conditions if b.is_bound}

    def product(a: Agent) -> bool:  # made, written in a state the reaction changes or a bond it
        # makes; made new, in the state it starts in
        return any(m.name == a.name and _compatible(m, a, set()) and (
            _new_may_be(m, a) if not (before := [t for t in takes if t.name == m.name]) else any(
                _changed(t, m) & _facets(a).keys() or (bonds(m) - bonds(t)) & bonds(a)
                for t in before)) for m, e in makes if e > 0)

    if made := [(i, a) for i, a in feeding if product(a)
                and not (own is not None and _form(own) == _form(a))]:
        rows = key.split(JOIN)
        by = " and ".join(dict.fromkeys(f"row {rows[i]!r}" for i, _ in made))
        raise MechanismError(
            f"binding {key!r}: " + ", ".join(sorted({_agent_said(a) for _, a in made}))
            + f", which row {rows[-1]!r} makes, drives its reaction through {by}, and the "
            "reaction's net rate holds its products absent, so no rate shows the sign the chain "
            "gives it. " + (
                f"Product inhibition needs no row: remove {by}, and read the product in the last "
                "row's own rate by the role holding it (`obj_to`; joined, `obj_to_<row>`, a list "
                "role's item first: `obj_to_<item>_<row>`)"
                if isinstance(last, (Conversion, PopulationTransition)) else
                f"Product inhibition needs no row, and no role of row {rows[-1]!r} reads its "
                f"product: bind {by} apart")
        )


def _states(agent: Agent) -> dict[tuple, object]:
    """The states ``agent`` is written in (:func:`_facets`), its partners too."""
    return _facets(agent) | {("bond", _n(b.agent.name)): b.is_bound
                             for b in agent.bound_conditions}


def _route(over: tuple[Statement, ...], steps: set[int], signs: tuple) -> list[int]:
    """The rows a joint binding's reaction runs through: its steps but ways back
    (:func:`_reverses`); rows beside them taking or making a molecule they take or make (`S{-pS1}
    is degraded`, `A -> P by J` beside `S -> P by K`), but ways back of theirs; control rows
    turning a state those take their molecule in, but those putting one back
    (:func:`_puts_back`); and the last row."""
    from .statements import taken_and_made

    end, starts = len(over) - 1, _start_locations(over)
    on = [*sorted(steps), end]
    has = {_n(n) for k in on for a in [*taken_and_made(over[k])[0],
                                       *(x for x, _ in taken_and_made(over[k])[1])]
           for n in _in_complex(a)}
    route = [i for i in range(end) if not (isinstance(over[i], (*_CONTROL, Complex))
                                           or _reverses(over[i], over[end], starts))
             and (i in steps or not any(_reverses(over[i], over[k], starts) for k in on)
                 and has & set(_net(*taken_and_made(over[i]))))]
    route = [i for i in route if not (signs[i] == {-1} and any(
        _reverses(over[i], over[k], starts) for k in [*route, end] if k != i))] + [end]
    asked = [t for i in route for t in taken_and_made(over[i])[0]]

    def feeds(row: Statement) -> bool:
        taken, made = taken_and_made(row)
        return any(t.name == m.name and any(
            _states(t).get(k) == v for k, v in _states(m).items() if _states(x).get(k) != v)
            for m, e in made if e > 0 for x in taken for t in asked)

    return sorted({*route, *(i for i, o in enumerate(over) if isinstance(o, _CONTROL)
                             and feeds(o) and not any(_puts_back(o, over[k]) for k in route))})


#: Beyond these, a binding's ways through are not followed (:func:`_ways_through`).
_MOST_FORMS, _MOST_WAYS = 200, 2000


def _ways_through(over: tuple[Statement, ...], route: list[int], seeds: list[Agent] | None,
                  beside: set[int]) -> tuple[list[tuple], list[list[int]], set, dict] | None:
    """The reactions the rules of the ``route`` rows run on the forms ``seeds`` and they make,
    each ``(row, taken, made)``, a form its name and every state any of them writes (unwritten,
    the one it starts in); the elementary ways through them, each the least set of reactions, with
    how often each turns, using up as much of every form as they make of it, ``seeds`` apart
    (double description); the forms balanced so; and each form's molecule. ``None`` past
    :data:`_MOST_FORMS` or :data:`_MOST_WAYS`."""
    from .statements import taken_and_made

    starts = _start_locations(over)
    sides = {i: taken_and_made(over[i]) for i in route}
    keys: dict[str, set] = {}
    for a in [*(seeds or ()), *(a for i in route
                                for a in [*sides[i][0], *(x for x, _ in sides[i][1])])]:
        keys.setdefault(a.name, set()).update(_states(a))
    agents: dict[tuple, Agent] = {}

    def form(a: Agent, base: Agent | None = None) -> tuple:
        """``a`` complete: in the states ``base`` is in where ``a`` writes none, else the ones it
        starts in."""
        out = _with_facets(deepcopy(base) if base is not None else Agent(a.name), a,
                           set(_facets(a)))
        out.bound_conditions = [b for b in out.bound_conditions
                                if ("bond", _n(b.agent.name)) not in _states(a)] + [
            deepcopy(b) for b in a.bound_conditions]
        have = _states(out)
        for k in sorted(keys[a.name] - set(have), key=repr):
            if k[0] == "mod":
                out.mods.append(ModCondition(*k[1:], False))
            elif k[0] == "activity":
                out.activity = ActivityCondition(k[1], False)
            elif k[0] == "location":
                out.location = starts.get(a.name)
            elif k[0] == "bond":
                out.bound_conditions.append(BoundCondition(Agent(k[1]), False))
        key = (a.name, tuple(sorted(_states(out).items(), key=repr)))
        agents.setdefault(key, out)
        return key

    def fits(s: tuple, a: Agent) -> bool:
        have = dict(s[1])
        return s[0] == a.name and all(have.get(k) == v for k, v in _states(a).items())

    def expand(given: set) -> tuple[set, set] | None:
        forms, reactions, grew = set(given), set(), True
        while grew:
            grew = False
            for i in route:
                taken, made = sides[i]
                for these in _product(*[[s for s in sorted(forms, key=repr) if fits(s, t)]
                                        for t in taken]):
                    used, out = set(), []
                    for m, e in (x for x in made if x[1] > 0):
                        j = next((j for j, t in enumerate(taken)
                                  if t.name == m.name and j not in used), None)
                        used.add(j)
                        out.append(form(m, agents[these[j]] if j is not None else None))
                    r = (i, tuple(sorted(these, key=repr)), tuple(sorted(out, key=repr)))
                    if r[1] != r[2] and r not in reactions:
                        reactions.add(r)
                        grew |= not set(out) <= forms
                        forms |= set(out)
            if len(forms) > _MOST_FORMS:
                return None
        return forms, reactions

    # Seeded: ``seeds`` (else what the last row takes, but what a row makes), then what a row those
    # do not fire takes, but what a row makes (X{-pS5} of `Y phosphorylates X` beside `Z ->
    # X{pS5}`).
    made = {form(m) for i in route for m, e in sides[i][1] if e > 0}
    given = ({form(t) for t in sides[route[-1]][0]} - made if seeds is None
             else {form(a) for a in seeds})
    if (out := expand(given)) is None:
        return None
    fired = {r[0] for r in out[1]}
    given |= {form(t) for i in route if i not in fired for t in sides[i][0]} - made
    if (out := expand(given)) is None:
        return None
    # What the last row makes, a row beside the reaction does not take on its way.
    last = {x for r in out[1] if r[0] == route[-1] for x in r[2]} - given
    reactions = sorted((r for r in out[1] if r[0] not in beside or not last & set(r[1])),
                       key=repr)
    balanced = sorted({x for r in reactions for x in r[2]} & {x for r in reactions for x in r[1]}
                      - given, key=repr)
    rows = [([r[2].count(x) - r[1].count(x) for x in balanced],
             [int(k == n) for k in range(len(reactions))]) for n, r in enumerate(reactions)]
    for m in range(len(balanced)):
        up, down = [w for w in rows if w[0][m] > 0], [w for w in rows if w[0][m] < 0]
        new = []
        for p in up:
            for q in down:
                both = {k for k, x in enumerate(p[1]) if x} | {k for k, x in enumerate(q[1]) if x}
                if any(o is not p and o is not q and {k for k, x in enumerate(o[1]) if x} <= both
                       for o in rows):
                    continue
                a, b = -q[0][m], p[0][m]
                w = ([a * x + b * y for x, y in zip(p[0], q[0])],
                     [a * x + b * y for x, y in zip(p[1], q[1])])
                g = math.gcd(*w[0], *w[1])
                new.append(([x // g for x in w[0]], [x // g for x in w[1]]))
        rows = [w for w in rows if w[0][m] == 0] + new
        if len(rows) > _MOST_WAYS:
            return None
    return reactions, [w[1] for w in rows], set(balanced), agents


def _refuse_unbalanced(over: tuple[Statement, ...], rows: list[str], steps: set[int],
                       signs: tuple, composed: Composed | None) -> None:
    """Refuse a joint binding whose rows are not one reaction, followed from what the composed
    reaction takes (:func:`_ways_through`, over :func:`_route`). Every way through the last row
    gives one net reaction, of whole molecules (two isozymes add up; not ALDO's `F16BP -> DHAP +
    G3P` and TPI's `DHAP -> G3P` before GAPDH's G3P, half an F16BP a turn); every row lies on one,
    or beside them makes only what the reaction makes (`J increases P`), or changes the reaction's
    molecules as it does (`GLC + ATP -> G6P + ADP` by HK1 beside HK2's `GLC -> G6P`), where the
    reaction makes something or the row nothing; and nothing turns on its own (`A -> B + X by
    E`, `B -> C by F`, `C -> A by G` before `A -> P by K`, making X from nothing). Refused so, a
    row taking away what the reaction takes, makes or goes through (`S{-pS1} is degraded` beside
    `K phosphorylates S`), or making what it makes from another (`A -> P by J` beside `S -> P by
    K`). A catalyst going round (E of `E + S -> ES`, `ES -> EP`, `EP -> E + P`) is part of a way
    through."""
    from .constraints import _subject

    end, key = len(over) - 1, JOIN.join(rows)
    route = _route(over, steps, signs)
    beside = {i for i in route[:-1] if i not in steps and not isinstance(over[i], _CONTROL)}
    if (found := _ways_through(over, route, composed and composed.takes, beside)) is None:
        raise MechanismError(
            f"binding {key!r}: its rows make more forms, or ways through them, than a binding "
            "follows: bind some apart")
    reactions, ways, balanced, agents = found
    starts = _start_locations(over)

    def shown(x: tuple) -> str:
        """``x`` written in the states it is told apart by, or is in but its start."""
        a, keep = deepcopy(agents[x]), {k for n, k in told if n == x[0]}
        a.mods = [m for m in a.mods if m.is_modified
                  or ("mod", m.mod_type, m.residue, m.position) in keep]
        a.activity = a.activity if a.activity is not None and (
            a.activity.is_active or ("activity", a.activity.activity_type) in keep) else None
        a.bound_conditions = [b for b in a.bound_conditions
                              if b.is_bound or ("bond", _n(b.agent.name)) in keep]
        a.location = None if a.location == starts.get(a.name) and (
            "location",) not in keep else a.location
        return _agent_said(a)

    def turns(way: list[int], i: int) -> int:
        return sum(n for n, r in zip(way, reactions) if r[0] == i)

    # A form as the binding tells it apart: by the states its rows turn or write two ways (S{pS5}
    # is S beside `S -> P`, not beside `S{-pS5} -> P`).
    from .statements import taken_and_made

    written: dict[tuple, set] = {}
    for a in (a for i in route for t, m in [taken_and_made(over[i])]
              for a in [*t, *(x for x, _ in m)]):
        for k, v in _states(a).items():
            written.setdefault((a.name, k), set()).add(v)
    told = {(x[0], k) for r in reactions for x in r[1] for q in reactions for y in q[2]
            if x[0] == y[0] for k, v in x[1] if dict(y[1]).get(k) != v} | {
        k for k, vs in written.items() if len(vs) > 1}
    rep: dict[tuple, tuple] = {}

    def plain(x: tuple) -> tuple:
        return rep.setdefault((x[0], tuple((k, v) for k, v in x[1] if (x[0], k) in told)), x)

    def net(way: list[int]) -> dict[tuple, Fraction]:
        out: dict[tuple, int] = {}
        for n, r in zip(way, reactions):
            for x in {*r[1], *r[2]} - balanced:
                y = plain(x)
                out[y] = out.get(y, 0) + n * (r[2].count(x) - r[1].count(x))
        per = turns(way, end) or 1
        return {x: Fraction(v, per) for x, v in out.items() if v}

    def said(n: dict) -> str:
        def side(sign: int) -> str:
            return " + ".join(f"{abs(v)} " * (abs(v) != 1) + shown(x)
                              for x, v in sorted(n.items(), key=repr) if v * sign > 0)
        return f"{side(-1) or 'nothing'} -> {side(1) or 'nothing'}"

    def by(way: list[int]) -> str:
        return ", ".join(repr(rows[i]) for i in route if turns(way, i))

    through = [w for w in ways if turns(w, end)]
    nets = [net(w) for w in through]
    made = {x for n in nets for x, v in n.items() if v > 0}

    names = {x[0] for n in nets for x in n}

    def beside(w: list[int]) -> bool:
        """Making beside the ways through what they make: a source (`J increases P`), or a way
        changing the reaction's molecules as one does (`GLC + ATP -> G6P + ADP` by HK1 beside
        HK2's `GLC -> G6P`)."""
        n = net(w)
        own = {x: v for x, v in n.items() if x[0] in names}
        return bool(n) and (all(v > 0 and x in made for x, v in n.items()) or (
            own in nets and any(v < 0 for v in own.values()) and (
                any(v > 0 for v in nets[0].values()) or all(v < 0 for v in n.values()))))

    on = {i for w in [*through, *filter(beside, set(map(tuple, ways)) - set(map(tuple, through)))]
          for i in route if turns(list(w), i)}
    def cyclic(way: list[int]) -> bool:
        """Whether ``way`` goes round, a form it makes leading back to one it takes."""
        after = {}
        for n, r in zip(way, reactions):
            for x in r[1] if n else ():
                after.setdefault(x, set()).update(r[2])
        seen, todo = set(), [(x, x) for x in after]
        while todo:
            start, x = todo.pop()
            for y in after.get(x, ()):
                if y == start:
                    return True
                if (start, y) not in seen:
                    seen.add((start, y))
                    todo.append((start, y))
        return False

    idle = set(route) - on
    if loops := [w for w in ways if not turns(w, end) and not beside(w) and cyclic(w) and (
            net(w) or any(turns(w, i) for i in idle))]:
        loop, n = loops[0], net(loops[0])
        ring = {i for i in route if turns(loop, i)}
        back = {x for k, r in enumerate(reactions) if loop[k] for x in r[2]}
        off = next(((i, x) for i in route if i not in ring for k, r in enumerate(reactions)
                    if r[0] == i for x in r[1] if x in back), None)
        used, extra = ([x for x, v in n.items() if v < 0], [x for x, v in n.items() if v > 0])
        raise MechanismError(
            f"binding {key!r}: rows {by(loop)} go round a loop, giving back what they take"
            + (f", `{shown(off[1])}` too, which row {rows[off[0]]!r} takes from it" if off else
               ", using nothing up" if not used else "")
            + ": a turn of a loop is no step of one reaction, "
            + ("the loop's catalysts reading as its own" if any(
                _subject(over[k]) is not None for k in ring) else "and it composes to nothing")
            + ". " + ("Write what each turn " + " and ".join(
                f"{verb} ({', '.join(f'`{shown(x)}`' for x in xs)})"
                for verb, xs in (("uses up", used), ("makes", extra)) if xs)
                + " in rows of their own, without the loop, or bind the rows apart" if extra
                else "Bind the rows apart"))
    if idle:
        i = min(idle)
        own = next(({x: r[2].count(x) - r[1].count(x) for x in {*r[1], *r[2]}}
                    for r in reactions if r[0] == i), None)
        raise MechanismError(
            f"binding {key!r}: row {rows[i]!r}" + (f" (`{said(own)}`)" if own else "")
            + f" is on no way through the reaction of row {rows[end]!r}"
            + (f" (`{said(nets[0])}`)" if nets else "") + ", nor beside it making what it makes: "
            "folded, nothing in the rate would stand for what the row does. Bind the row apart")
    if part := next((n for n in nets if any(v.denominator > 1 for v in n.values())), None):
        raise MechanismError(
            f"binding {key!r}: each turn of row {rows[end]!r} is `{said(part)}`, part of a "
            "molecule, which no reaction takes or makes: end the binding before row "
            f"{rows[end]!r}, or bind the rows apart")
    if len(distinct := [n for k, n in enumerate(nets) if n not in nets[:k]]) > 1:
        a, b = (next(w for w in through if net(w) == n) for n in distinct[:2])
        raise MechanismError(
            f"binding {key!r}: its rows make the reaction of row {rows[end]!r} two ways, "
            f"`{said(distinct[0])}` by rows {by(a)} and `{said(distinct[1])}` by rows {by(b)}: "
            "one rate is not both. Write them alike, or bind the rows apart")
    if not distinct or not distinct[0]:
        raise MechanismError(
            f"binding {key!r}: its rows undo each other, composed into a reaction that changes "
            "nothing: bind them apart")


def _fresh(model: pysb.Model, x: Agent, form: dict) -> bool:
    """Whether ``x``, made new or seeded, is in states ``form`` (:attr:`Emission.folded_forms`)
    may be in: free of partners it is not written bound to, bound to none the form is free of."""
    agent = Agent._from_json(form["agent"])
    have = _made_new(model, x)
    bound = {_n(bc.agent.name) for bc in x.bound_conditions if bc.is_bound}
    return _n(x.name) == _n(agent.name) and (form["any"] or all(
        have.get(k, False if k[0] in ("mod", "activity") else None if k[0] == "mut" else v) == v
        for k, v in _modelled(agent).items()) and all(
        (_n(bc.agent.name) in bound) == bc.is_bound for bc in agent.bound_conditions))


def refuse_unfolded(
    rows: list[tuple], emissions: list[Emission], made: dict[str, Agent], read: dict[str, Agent],
    model: pysb.Model, varying: frozenset[str] = frozenset(),
) -> None:
    """Refuse a chain that folds away a form (:attr:`Emission.folded_forms`) that a row outside it,
    a seed (``made``) or a species the problem reads (``read``) makes or acts on: no rule makes the
    form any more. A form counts as made where something makes, or takes and changes, the agent in
    states the form may be in, and as read only where a pattern writes every state of it. A
    molecule folded out and read nowhere (``amount``) counts where anything makes or takes it, or
    seeds it at an amount the conditions set (the seeds ``varying``) or in no form its rows take;
    one read that a folded row takes away (``read``), where anything makes it. Another binding
    is read as it is built."""
    from .constraints import _subject
    from .statements import taken_and_made

    fresh = partial(_fresh, model)

    def sides(x: Agent) -> list[Agent]:  # a seed's molecules, each bound as it holds them
        return [x, *(replace_bonds(bc.agent, [*bc.agent.bound_conditions, BoundCondition(
            Agent(x.name))]) for bc in x.bound_conditions if bc.is_bound)]

    def replace_bonds(agent: Agent, bonds: list) -> Agent:
        agent = deepcopy(agent)
        agent.bound_conditions = bonds
        return agent

    def held(form: dict, emission: Emission) -> set[str]:
        """The partners a folded binding of ``emission`` binds the form's molecule to."""
        name = _n(Agent._from_json(form["agent"]).name)
        return {_n(b.agent.name) for b in Agent._from_json(form["agent"]).bound_conditions
                if b.is_bound} & {_n(m.name) for p in emission.folded
                                  if isinstance(stmt := stmts.get(p), Complex)
                                  and name in {_n(m.name) for m in stmt.members}
                                  for m in stmt.members}

    def bonded(x: Agent, form: dict, partners: set[str]) -> bool:  # bound as a folded binding binds
        return _n(x.name) == _n(Agent._from_json(form["agent"]).name) and bool(
            {_n(b.agent.name) for b in x.bound_conditions if b.is_bound} & partners)

    def touches(x: Agent, form: dict, acts: bool) -> bool:
        agent = Agent._from_json(form["agent"])
        if _n(x.name) != _n(agent.name):
            return False
        if form["any"]:
            return True
        a, b = _facets(x), _facets(agent)
        if acts:
            return bool(a.keys() & b.keys()) and all(a[k] == b[k] for k in a.keys() & b.keys())
        return bool(b) and all(a.get(k) == v for k, v in b.items())

    def amount(taken, given, form: dict) -> bool:
        name = _n(Agent._from_json(form["agent"]).name)
        took, gave = {_n(x.name) for x in taken}, {_n(x.name): e for x, e in given}
        return (name in gave and (gave[name] < 0 or name not in took)) or (
            name in took and name not in gave)

    stmts = {row[2]: row[0] for row in rows}
    ends = {e.joint[-1]: e for e in emissions if e.joint}

    def met(agent: Agent) -> bool:  # seeded, from any side, or made by a rule
        form = {"agent": agent.to_json(), "any": False}
        return any(fresh(y, form) for x in made.values() for y in sides(x)) or any(
            _makes(model, rule, agent, 1, forward=True) for rule in model.rules)

    for end in ends.values():
        if stuck := _unstarted(tuple(stmts[p] for p in end.joint), met, model):
            j, agent, by = stuck
            raise MechanismError(
                f"binding {JOIN.join(end.joint)!r}: row {end.joint[j]!r} needs "
                f"`{_agent_said(agent)}`, which only "
                f"{', '.join(repr(end.joint[h]) for h in by)} form, each waiting on what the "
                "others form: nothing starts them, so as rows of their own they would never fire, "
                "which folded into the reaction no rule shows. Declare it in `seeds`, or bind the "
                "rows apart"
            )
    # Each reaction as the model builds it: what takes part in it (its statement, else its
    # composite), the agents it reads, its prefix and binding, and the name of a catalyst its
    # folded rows change, folded out of its rule (MEK of RAF -> MEK -> ERK).
    built: list[tuple[Statement | Composed, list[Agent], str, tuple[str, ...], set[str]]] = []
    for (stmt, _, prefix, *_), emission in zip(rows, emissions):
        joint = emission.joint or (prefix,)
        if prefix != joint[-1]:
            continue
        c, changes = _subject(stmt), {_n(x.name) for x in _changes(stmt)}
        out = {_n(c.name)} & {_n(x.name) for p in emission.folded for x in _changes(stmts[p])} - (
            changes) if c is not None else set()
        # A composite reads what it keeps of the last row: its catalysts; a chain, its inputs and
        # what it folds out unread, which it takes as present.
        named = [x for x in named_agents(stmt) if not (emission.reaction and _n(x.name) in changes)
                 and _n(x.name) not in out]
        named += [Agent._from_json(a) for given in emission.implied.values() for a in given]
        named += [Agent._from_json(f["agent"]) for f in emission.folded_forms if f.get("amount")]
        built.append((Composed.from_json(emission.reaction) if emission.reaction else stmt, named,
                      prefix, joint, out))
    for emission in emissions:
        for form in emission.folded_forms:
            if form.get("need"):
                agent = Agent._from_json(form["agent"])
                if not met(agent) and (by := form.get("by")):
                    raise MechanismError(
                        f"binding {JOIN.join(emission.joint)!r}: row {form['need']!r} needs "
                        f"`{_agent_said(agent)}`, which only row{'s' * (len(by) > 1)} "
                        f"{', '.join(map(repr, by))} form{'s' * (len(by) == 1)}, folded beside "
                        "it, so no rule forms it and nothing seeds it: the reaction would never "
                        f"run. Bind {', '.join(map(repr, by))} apart, or declare it in `seeds`"
                    )
                if not met(agent):
                    raise MechanismError(
                        f"binding {JOIN.join(emission.joint)!r}: row {form['need']!r} needs "
                        f"`{_agent_said(agent)}`, which no row that fires forms and nothing "
                        "seeds, so as a row of its own it would never fire, which folded into the "
                        "reaction no rule shows. Add the row that forms it, declare it in "
                        "`seeds`, or bind the row apart"
                    )
                continue
            rows_, how = [], ""
            for reaction, named, prefix, joint, out in built:
                if prefix in emission.joint or form.get("read"):  # read: what a rule makes alone
                    continue
                taken, given = taken_and_made(reaction)
                taken = [x for x in taken if _n(x.name) not in out]
                given = [(a, e) for a, e in given if _n(a.name) not in out]
                if form.get("amount"):  # a binding changes each member's free amount alike
                    hit = amount(taken, given, form) or isinstance(
                        reaction, Complex) and any(
                        _n(m.name) == _n(Agent._from_json(form["agent"]).name)
                        for m in reaction.members) or not form["any"] and any(
                        touches(x, form, True) for x in [*taken, *(a for a, _ in given)])
                else:
                    names = {_n(x.name) for x in taken}
                    hit = any(touches(x, form, True) for x in taken) or any(
                        fresh(a, form) if e > 0 and _n(a.name) not in names
                        else touches(a, form, True) for a, e in given
                    ) or any(touches(x, form, False) for x in named)
                label = f"row {prefix!r}" if len(joint) == 1 else f"binding {JOIN.join(joint)!r}"
                if hit and label not in rows_:
                    rows_.append(label)
            if form.get("amount") and not form.get("read"):  # folded elsewhere, as written
                for (reaction, _, prefix, *_), other in zip(rows, emissions):
                    joint = other.joint
                    if not joint or set(joint) & set(emission.joint) or prefix not in ends[
                            joint[-1]].folded:
                        continue
                    taken, given = taken_and_made(reaction)
                    label = f"binding {JOIN.join(joint)!r}"
                    if label not in rows_ and (amount(taken, given, form) or isinstance(
                            reaction, Complex) and any(
                            _n(m.name) == _n(Agent._from_json(form["agent"]).name)
                            for m in reaction.members)):
                        rows_.append(label)
            # Read by its rules too: a scheme's may make more than its rows claim.
            for other in emissions:
                joint = other.joint or (other.prefix,)
                label = f"row {joint[0]!r}" if len(joint) == 1 else f"binding {JOIN.join(joint)!r}"
                if label not in rows_ and not set(joint) & set(emission.joint) and any(
                        _makes(model, model.rules[r], Agent._from_json(form["agent"]), e)
                        for r in other.rules if r in model.rules.keys()
                        for e in ((1,) if form.get("read") else (1, -1))):
                    rows_.append(label)
            if form.get("read"):
                seeds = species = []
            elif form.get("amount"):
                name = _n(Agent._from_json(form["agent"]).name)
                own = [n for n, x in made.items() if any(_n(y.name) == name for y in sides(x))]
                over = tuple(stmts[p] for p in emission.joint)
                seeds, how = [n for n in own if n in varying], " at what the conditions set"
                if not seeds and not all(met(x) for x in _starts_as(over, name, model)):
                    seeds, how = own, " in a form its rows do not take"
                species = [n for n, x in read.items() if _n(x.name) == name]
            else:
                # A seed of what the binding's rate reads, its rules not holding it (a catalyst
                # folded out, read), is that amount, in whatever form.
                rules = [model.rules[r] for r in emission.rules if r in model.rules.keys()]
                own = {mp.monomer.name for rule in rules
                       for o in _observables(rule.rate_forward)
                       for cp in o.reaction_pattern.complex_patterns for mp in cp.monomer_patterns
                       } - {mp.monomer.name for rule in rules
                            for side in (rule.reactant_pattern, rule.product_pattern)
                            for cp in side.complex_patterns if cp is not None
                            for mp in cp.monomer_patterns}
                # Not a complex a folded binding forms, from any side or in part: none but that
                # binding forms it.
                partners = held(form, emission)
                seeds = [n for n, x in made.items() if any(
                    fresh(y, form) and (form["any"] or partners or _n(y.name) not in own)
                    or bonded(y, form, partners) for y in sides(x))]
                species = [n for n, x in read.items() if touches(x, form, False)]
            if not (rows_ or seeds or species):
                continue
            agent = _agent_said(Agent._from_json(form["agent"]))
            key = JOIN.join(emission.joint)
            does = (("makes, changes or takes it away", "make, change or take it away")
                    if form.get("amount")
                    else ("makes or acts on it", "make or act on it"))
            uses = "; ".join(f"{', '.join(who)} {verbs[len(who) > 1]}" for who, verbs in (
                (rows_, does), (seeds, (f"starts it{how}", f"start it{how}")), (species, ("reads it", "read it"))
            ) if who)
            fix = (["join those rows into the binding where they drive its reaction, or repeat "
                    "the rows forming what they need in a binding of their own"]
                   if rows_ else []) + (
                ["seed or read what the reaction takes or makes"]
                if species or seeds and not form.get("amount") else [])
            if form.get("read"):
                raise MechanismError(
                    f"binding {key!r} folds a row taking {agent} away into a rate that reads it, so "
                    f"{agent} is no longer lost, but {', '.join(rows_)} "
                    f"{'make' if len(rows_) > 1 else 'makes'} it: it would only build up. Join "
                    "those rows into the binding, or bind the row taking it away apart"
                )
            if form.get("amount"):
                raise MechanismError(
                    f"binding {key!r} folds `{agent}` out of its reaction, read nowhere, so the "
                    f"rate does not follow its amount, but {uses}. "
                    + ", ".join(["Read it in the rate by its role", *fix, "or bind the rows apart"])
                )
            raise MechanismError(
                f"binding {key!r} folds `{agent}` away" + (", every form of it," if form["any"]
                                                          else "")
                + f" as a step of one reaction, so no rule makes it, but {uses}. "
                + f"{', '.join(fix).capitalize()}, or bind the conversion that makes it apart"
            )


def _rebuild(rule: pysb.Rule, model: pysb.Model, composed: Composed) -> None:
    """``rule`` taking and making what ``composed`` does, its catalysts (a molecule alone written
    alike on both sides) kept, each agent written as :func:`agent_pattern` writes it: a molecule
    the rule makes new, in full; a catalyst the composite takes and gives back once, beside the
    rule's own (E of `A + E -> S + E` before `S -> P by E`)."""
    left = list(rule.reactant_pattern.complex_patterns)
    right = list(rule.product_pattern.complex_patterns)
    kept = [cp for cp in left if cp is not None and any(str(cp) == str(c) for c in right)]
    takes, makes = list(composed.takes), list(composed.makes)
    for name in (cp.monomer_patterns[0].monomer.name for cp in kept
                 if len(cp.monomer_patterns) == 1):
        a = next((a for a in takes if _n(a.name) == name), None)
        twin = a is not None and next((m for m in makes if m[1] > 0 and _form(m[0]) == _form(a)),
                                      None)
        if twin:
            takes.remove(a)
            makes.remove(twin)
    composed = Composed(takes, makes)
    lhs = [*(copy(cp) for cp in kept),
           *(pysb.ComplexPattern(agent_pattern(model, a), None) for a in composed.takes)]
    carried = Counter(mp.monomer.name for cp in lhs for mp in cp.monomer_patterns)
    carried.subtract(mp.monomer.name for cp in kept for mp in cp.monomer_patterns)

    def fresh(name: str) -> bool:
        carried[name] -= 1
        return carried[name] < 0

    rhs = [*(copy(cp) for cp in kept), *(pysb.ComplexPattern(agent_pattern(model, a, fresh), None)
                                         for a, e in composed.makes if e > 0)]
    rule.reactant_pattern, rule.product_pattern = ReactionPattern(lhs), ReactionPattern(rhs)
    rule.rule_expression = RuleExpression(rule.reactant_pattern, rule.product_pattern, False)


def _fold(rule: pysb.Rule, folded: set[str]) -> None:
    """``rule``, the reaction a chain folds into, without the catalysts the folded rows change (MEK
    of RAF -> MEK -> ERK), each written alike on both sides, alone or a complex of folded
    molecules (an enzyme written bound to the ligand a folded binding gives it), one copy each,
    never what the rule changes (ERK, though a folded row changes it too; the A a self-renewal
    copies)."""

    def lone(cp) -> bool:
        return cp is not None and all(mp.monomer.name in folded for mp in cp.monomer_patterns)

    # INDRA writes a missing catalyst as `None` on both sides (`A() + None >> None + B()`).
    left = [cp for cp in rule.reactant_pattern.complex_patterns if cp is not None]
    right = [cp for cp in rule.product_pattern.complex_patterns if cp is not None]
    removed: set[str] = set()
    for cp in list(left):
        names = {mp.monomer.name for mp in cp.monomer_patterns}
        if lone(cp) and not names & removed and (
            twin := next((c for c in right if str(c) == str(cp)), None)
        ):
            left.remove(cp)
            right.remove(twin)
            removed |= names
    rule.reactant_pattern, rule.product_pattern = ReactionPattern(left), ReactionPattern(right)
    rule.rule_expression = RuleExpression(rule.reactant_pattern, rule.product_pattern, False)


def _enter(rule: pysb.Rule, entering) -> None:
    """``rule`` with the inputs ``entering`` (a pattern each, called once a side) as catalysts."""
    lhs = ReactionPattern([*rule.reactant_pattern.complex_patterns,
                           *(as_complex_pattern(e()) for e in entering)])
    rhs = ReactionPattern([*rule.product_pattern.complex_patterns,
                           *(as_complex_pattern(e()) for e in entering)])
    rule.reactant_pattern, rule.product_pattern = lhs, rhs
    rule.rule_expression = RuleExpression(lhs, rhs, False)


def _as_read(stmt: Statement, made) -> Statement:
    """``stmt`` as a chain reads it: without each state another statement of ``made`` makes on its
    agents (:func:`_without_made`), but one ``stmt`` turns too (an input of it, :func:`_links`) or
    one taking what ``stmt`` makes (E{pS1} given back by `ES -> E{pS1} + P` after `E{pS1} + S ->
    ES`), a transphosphorylation's partner bond kept, its claim's. A molecule it makes new it makes
    in the states it writes."""
    from .statements import taken_and_made

    # Nor one putting back what ``stmt`` makes, beside it (a kinase beside `A{pS1} becomes A`).
    made = [m for m in made if m is not stmt and "input" not in _links(m, stmt)
            and not _undoes(m, stmt)]
    taken = {a.name for a in taken_and_made(stmt)[0]}
    new = {a.name for a, e in taken_and_made(stmt)[1] if e > 0} - taken

    def anew(m: Statement) -> set[str]:
        """What ``m``, taking what ``stmt`` makes, makes new from it."""
        return {a.name for a, e in taken_and_made(m)[1] if e > 0} - {
            a.name for a in taken_and_made(m)[0]} if "takes" in _links(stmt, m) else set()

    def read(a: Agent) -> Agent:
        return a if a.name in new else _without_made(a, [m for m in made if a.name not in anew(m)])

    out = copy(stmt)
    for role in out._agent_order:
        value = getattr(out, role, None)
        if isinstance(value, list):
            setattr(out, role, [read(a) for a in value])
        elif isinstance(value, Agent):
            setattr(out, role, read(value))
    if isinstance(out, Transphosphorylation):
        out.enz = copy(out.enz)
        out.enz.bound_conditions = stmt.enz.bound_conditions
    return out


def _without_made(agent: Agent, made: tuple[Statement, ...]) -> Agent:
    """``agent`` without each state a statement of ``made`` turns on an agent of its name to the
    value it is written in (:func:`_turns`: a site modified, or unmodified by a removal, a move, a
    conversion) or makes it new in, a bond to a partner it binds; an activity a control row turns
    either way, its input. The form the rows making it so take it in, as read, as far as they agree, is
    kept: `M{pS1}` that only `K phosphorylates M{mut:V600E}` makes is `M{mut:V600E}`, the active K
    of `X activates K{pS5}` is `K{pS5}`. A statement putting back to its start what another makes
    (:func:`_chain_links`) makes nothing."""
    from .statements import taken_and_made

    froms, stripped = [], set()
    starts = _start_locations(tuple(made))
    for stmt in (s for s in made if not (_restores(s, starts) and any(_undoes(s, o) for o in made))):
        has = _facets(agent)
        strip = {k for k, v in (_turns(stmt) | _made_states(stmt)).get(agent.name, {}).items()
                 if k in has and (has[k] == v or isinstance(stmt, _CONTROL))}
        if isinstance(stmt, _CONTROL):
            if ("activity", getattr(agent.activity, "activity_type", None)) in strip and (
                    agent.activity.is_active) and _turn(stmt)[2] is True:
                froms.append(_object(stmt))
        elif strip:  # as read in turn, not through its way back: `M{pS5, @nucleus}` a
            # phosphorylation and a move make
            froms += [_without_made(t, [m for m in made if m is not stmt and not _undoes(m, stmt)])
                      for t in taken_and_made(stmt)[0] if t.name == agent.name]
        stripped |= strip
        agent = _with_facets(agent, Agent(agent.name), strip)
        if isinstance(stmt, Complex) and agent.name in (names := {m.name for m in stmt.members}):
            agent.bound_conditions = [bc for bc in agent.bound_conditions
                                      if not (bc.is_bound and bc.agent.name in names)]
    if froms:
        agent = _with_facets(agent, froms[0], {
            k for k, v in _facets(froms[0]).items() if k[0] != "activity" and k not in stripped
            and k not in _facets(agent) and all(_facets(f).get(k) == v for f in froms)})
    return agent


def _monomer_policy(policy: str, library: dict[tuple[str, str], Policy]) -> str:
    """The INDRA policy whose monomer pass a row needs: its entry's, or for a written entry the
    one it was based on; ``default`` for the entries of this module, which build no sites."""
    entries = [fn for (_, p), fn in library.items() if p == policy]
    return getattr(entries[0], "indra_policy", "default") if entries else "default"


def _refuse_ruleless(
    rows: list[tuple], emissions: list[Emission], library, model: pysb.Model
) -> None:
    """Refuse a row whose entry built no rule: the model would not contain what it asserts, and a
    constant it minted would be fitted to nothing. INDRA builds a rule once, so the same statement
    in a second row built nothing beside an orphan ``kf``, and it builds none for an ActiveForm.
    The same statement is the same by name (:func:`statements.name_key`), as INDRA names its rules:
    one agent grounded in one row and not in the other was told to take a policy that builds one.
    Any other is told the rows that build its rules' names already, where alone it builds them,
    and which other entries of ``library`` build a rule for its statement. So is a row that built
    only some of them, met by a constant it minted that no rate reads: INDRA names a dissociation
    by its agents alone, so ``A binds B{pS1}`` beside ``A binds B`` built no ``A_B_dissociate``,
    and its ``kr`` was fitted to nothing."""
    rates = [r for rule in model.rules for r in (rule.rate_forward, rule.rate_reverse)]
    read = {
        s.name
        for r in rates
        if r is not None
        for s in (r.expand_expr() if isinstance(r, pysb.Expression) else r).free_symbols
    }
    for i, (row, emission) in enumerate(zip(rows, emissions)):
        if emission.rules and read.issuperset(emission.parameters):
            continue
        stmt, policy, prefix = row[:3]
        key = name_key(_state_unwritten(stmt))
        twin = next((r[2] for r in rows[:i] if name_key(_state_unwritten(r[0])) == key), None)
        if twin is not None and not emission.rules:
            raise MechanismError(
                f"row {prefix!r} asserts the statement of row {twin!r} again, and INDRA builds its "
                "rule once, so this row builds nothing: merge the two rows, or give one another "
                "policy"
            )
        taken = [r for r in _rules_alone(stmt, policy, library) if r not in emission.rules]
        clash = sorted({e.prefix for e in emissions if e is not emission and {*e.rules} & {*taken}})
        if emission.rules and not clash:
            continue
        stmt_type = type(stmt).__name__
        alone = {p: _rules_alone(stmt, p, library) for t, p in sorted(library) if t == stmt_type}
        others = [f"`{p}`" for p, rules in alone.items() if rules and p != policy]
        instead = (
            f"{', '.join(others)} build one for it: bind one, or write a mechanism with "
            "`mechanisms`" if others else "No other library entry builds one for it: write one "
            "with `mechanisms`, a `scheme` of its own rules"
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


def _rules_alone(stmt: Statement, policy: str, library) -> tuple[str, ...]:
    """The rules ``library``'s entry ``policy`` builds for ``stmt`` alone, none where it refuses
    it."""
    try:
        _, (emission,), *_ = _emit([(stmt, policy, "r", None, None)], {}, library)
    except MechanismError:
        return ()
    return emission.rules


def _refuse_unchanging(rows: list[tuple], emissions: list[Emission], model: pysb.Model) -> None:
    """Refuse a row that built a rule whose two sides are the same: the model would not contain
    what the row asserts, and the rule's constant would be fitted to nothing. A state written on
    an agent holds on both sides of a rule that sets it (:func:`_state_unwritten`), so the
    message names the agents' written states. A joint binding's rule is named as the binding's
    (:data:`statements.JOIN`)."""
    from .notation import agent_text

    for row, emission in zip(rows, emissions):
        stmt, policy, prefix = row[:3]
        said, kind = (
            (f"binding {JOIN.join(emission.joint)!r}", emission.entry[0]) if emission.joint
            else (f"row {prefix!r}", type(stmt).__name__)
        )
        stmts = [r[0] for r in rows if r[2] in emission.joint] or [stmt]
        for name in emission.rules:
            rule = model.rules[name]
            if not _unchanging(rule):
                continue
            written = []
            for agent in (a for s in stmts for a in s.real_agent_list()):
                if agent.mods or agent.activity or agent.location or agent.bound_conditions:
                    try:
                        written.append(agent_text(agent.to_json()))
                    except ValueError:
                        written.append(str(agent))
            raise MechanismError(
                f"{said}: {kind} under {policy!r} builds "
                f"`{rule.rule_expression}`, which changes nothing"
                + (
                    f": the row writes {', '.join(written)}, and a state written on an agent holds "
                    "on both sides of a rule that sets it. Leave the state the statement changes "
                    "off its agent, or give the row a mechanism that sets it"
                    if written
                    else ". Give the row a mechanism whose rule changes something"
                )
            )


def _fits(stmt: Statement, taken: Counter, made: Counter) -> bool:
    """Whether a rule or reaction taking ``taken`` molecules and making ``made`` (by monomer) makes
    new and uses up those ``stmt``'s claim does, no others: a conversion making A is no synthesis
    of it, one taking A into L no degradation, an inactivation of A no removal of its active
    form."""
    from .statements import taken_and_made

    before, given = taken_and_made(stmt)
    used = [] if isinstance(stmt, Complex) else [
        x for x in before if not any(a.name == x.name for a, _ in given)]
    new = {_n(a.name) for a, e in given if e > 0} - {_n(x.name) for x in before}
    gone = {_n(x.name) for x in used} | {_n(a.name) for a, e in given if e < 0}
    return set(made - taken) == new and set(taken - made) == gone


def _role_of(roles: Iterable[tuple[str, Agent]], agent: Agent) -> str:
    """How a joint binding's rate names ``agent``, of its ``roles``
    (:func:`schemes._agents`): the bare role holding that form, else one by position."""
    found = sorted((t for t, a in roles if _form(a) == _form(agent)),
                   key=lambda t: (bool(re.search(r"_\d+$", t)), t))
    return found[0] if found else _agent_said(agent)


def _agent_said(agent: Agent) -> str:
    from .notation import agent_text

    try:
        return agent_text(agent.to_json())
    except ValueError:  # what the notation cannot write
        return agent.name


def _makes(
    model: pysb.Model, rule: pysb.Rule, agent: Agent, effect: int, forward: bool = False
) -> bool:
    """Whether ``rule`` makes ``agent`` (``effect`` 1) or takes it away (``-1``): more molecules
    certainly in its states leave the rule than enter it, or fewer, either way for a ``|`` unless
    ``forward``."""
    try:
        want = agent_pattern(model, agent, partners=False)[0]
    except (MechanismError, KeyError):  # an agent no monomer stands for
        return False
    gain = (_count(rule.product_pattern, want) - _count(rule.reactant_pattern, want)) * effect
    return gain > 0 or (rule.is_reversible and not forward and gain < 0)


def _count(side: ReactionPattern, want: pysb.MonomerPattern) -> int:
    """How many molecules of ``side`` are certainly in the states ``want`` writes
    (:func:`pysb.pattern.match_complex_pattern`): a site a rule leaves unwritten is not."""
    from pysb.pattern import match_complex_pattern

    return sum(match_complex_pattern(pysb.as_complex_pattern(want), cp, count=True)
               for cp in side.complex_patterns if cp is not None)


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
    bonded = {(mp.monomer.name, site) for cp in lhs for mp in cp.monomer_patterns
              for site, x in mp.site_conditions.items()
              if isinstance(x[1] if isinstance(x, tuple) else x, int)}

    def fresh(name: str) -> bool:
        carried[name] -= 1
        return carried[name] < 0

    rhs = [pysb.ComplexPattern(agent_pattern(model, a, fresh), None) for a in after]
    # A molecule carried out of a complex it was taken in, its bond unwritten, is let go of
    # (`A{!B} -> A + B`).
    for mp in (mp for cp in rhs for mp in cp.monomer_patterns):
        for site in (s for name, s in bonded if name == mp.monomer.name):
            mp.site_conditions.setdefault(site, None)
    return ReactionPattern(lhs), ReactionPattern(rhs)


def _one_rule(stmt, model, prefix, policy, before, after, name, roles, delete_molecules=False):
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
    _add(model, k, rule)
    return Emission(
        (type(stmt).__name__, policy), prefix, roles, rules=(rule.name,), parameters=(k.name,)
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
        {"source": stmt.source.name, "target": stmt.target.name},
        rules=(rule.name,),
        parameters=(k.name,),
    )


#: The policy of a modification lost at a steady rate, with no named enzyme.
BASAL = "basal"


def _state_unwritten(stmt: Statement) -> Statement:
    """``stmt`` with the state it changes left off the agent it changes it on: the modified site,
    the regulated activity, the location. For the entries whose sides INDRA's
    ``get_monomer_pattern(..., extra_fields=...)`` builds, which puts the agent's written state
    over the rule's, so "AKT1{pS473} is dephosphorylated at S473" built ``pS473 >> pS473``.
    Schemes and written rates still read the agents as written."""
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


def _no_enzyme(stmt: Statement, prefix: str) -> None:
    """Refuse a `basal` row whose statement names an enzyme: the rule has no place for one, so the
    enzyme the row asserts would be left out of the model without a word."""
    if stmt.enz is not None:
        others = sorted(p for c, p in REGISTRY if c == type(stmt).__name__ and p != BASAL)
        raise MechanismError(
            f"row {prefix!r}: `{BASAL}` is a modification with no enzyme, and this statement names "
            f"{stmt.enz.name}, which it would leave out of the model. Drop the enzyme from the "
            f"statement, or give the row a policy that uses it: {others}"
        )


def _basal_removal(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``k·[modified]``: the modification comes off at a steady rate. INDRA's own default builds
    nothing for a removal with no enzyme, so without this a modification can only accumulate —
    and a transient modification could never decay."""
    _no_enzyme(stmt, prefix)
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
        {"sub": stmt.sub.name},
        rules=(rule.name,),
        parameters=(k.name,),
    )


def _conversion(policy: str, delete_molecules: bool) -> Policy:
    def apply(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
        """``k·[subj]·Π[obj_from]``: the reactants, each the complex its agent writes, become the
        products in the states theirs write; ``subj`` catalyses. INDRA's own Conversion takes one
        reactant and makes products in their base state, so a homodimerisation (2 A -> A:A), a
        cleavage into two products, or a product made in a stated form had no route."""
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
            {role: _role_names(getattr(stmt, role)) for role in stmt._agent_order},
            delete_molecules,
        )

    return apply


def _removal(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``k·[subj]·[obj]``, removing only the obj molecule: a partner it was bound to is freed
    (a ligand degraded while bound leaves its receptor behind), where
    INDRA's degradation deletes the whole complex."""
    catalyst = [stmt.subj] if stmt.subj is not None else []
    return _one_rule(
        stmt,
        model,
        prefix,
        RELEASE,
        catalyst + [stmt.obj],
        catalyst,
        "release",
        {"subj": _role_names(stmt.subj), "obj": stmt.obj.name},
        delete_molecules=True,
    )


@mechanism(IncreaseAmount, MASS_ACTION)
def _synthesis(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``k·[subj]``: obj is made, from nothing or catalysed by ``subj``, in the state the
    statement writes — INDRA's own IncreaseAmount makes it in its base state, so a protein made
    at a location or in a modified form had no route."""
    catalyst = [stmt.subj] if stmt.subj is not None else []
    return _one_rule(
        stmt,
        model,
        prefix,
        MASS_ACTION,
        catalyst,
        catalyst + [stmt.obj],
        "synthesis",
        {"subj": _role_names(stmt.subj), "obj": stmt.obj.name},
    )


mechanism(Conversion, MASS_ACTION)(_conversion(MASS_ACTION, False))
mechanism(Conversion, RELEASE)(_conversion(RELEASE, True))
mechanism(DecreaseAmount, RELEASE)(_removal)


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
        {"subj": _role_names(stmt.subj), "obj": stmt.obj.name},
    )


def _basal_addition(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``k·[unmodified]``: the modification goes on at a steady rate, with no named enzyme — a
    basal, ligand-independent modification. The counterpart of :func:`_basal_removal`."""
    _no_enzyme(stmt, prefix)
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
        {"sub": stmt.sub.name},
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
        {"members": _role_names(stmt.members)},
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
        {"members": _role_names(members)},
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
        {"members": _role_names(stmt.members)},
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
        {"enz": _role_names(stmt.enz), "sub": stmt.sub.name},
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
        (type(stmt).__name__, "dissociative"),
        prefix,
        {"sub": stmt.sub.name},
        rules=tuple(r.name for r in rules),
        parameters=(k.name,),
    )


for _cls in get_all_descendants(RemoveModification):
    mechanism(_cls, "dissociative")(_dissociative)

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
    statement, and an agent widening a bound had to look each one up. A Conversion with no product
    builds nothing, as INDRA's own does with several reactants: INDRA names its constant after the
    first product, and indexed past the end of none (:func:`_refuse_ruleless` names the entries
    that build it)."""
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
        return Emission(
            (type(stmt).__name__, entry),
            prefix,
            {role: _role_names(getattr(stmt, role)) for role in stmt._agent_order},
            rules=tuple(c.name for c in added if isinstance(c, pysb.Rule)),
            parameters=tuple(c.name for c in added if isinstance(c, pysb.Parameter)),
        )

    # The monomer pass (:func:`assemble`) must run the same policy: ``two_step`` gives the enzyme
    # and substrate the binding site its complex forms on, which the default pass does not.
    apply.indra_policy = name
    return apply


_indra_default = _indra("default")


def _role_names(value) -> str:
    if isinstance(value, list):
        return ",".join(a.name for a in value)
    return "" if value is None else value.name


def _dispatch_name(cls: type[Statement]) -> str:
    """The name INDRA's ``_dispatch`` looks a statement class's policies up by."""
    if issubclass(cls, RemoveModification) and cls in modclass_to_modtype:
        return modclass_to_modtype[cls]
    if issubclass(cls, RegulateActivity):
        return "regulateactivity"
    return cls.__name__.lower()


_INDRA_ASSEMBLY = {n for n, f in vars(_indra_assembler).items() if "_assemble_" in n and callable(f)}

for _cls in {c for base in statement_whitelist for c in (base, *get_all_descendants(base))}:
    mechanism(_cls, INDRA_DEFAULT)(_indra_default)
    # Every OTHER policy INDRA itself implements for this type, as ``indra_<policy>``: two_step
    # (enzyme-substrate complex, then release), michaelis_menten, hill, multi_way,
    # interactions_only. Only the pairs INDRA defines: its dispatch falls back to the default
    # without a word when a policy is missing, which would build one model under another's name.
    # Not atp_dependent, whose rate reads an ATP no statement names (:func:`refuse_unnamed`).
    for _name in sorted(_INDRA_ASSEMBLY):
        _kind, _policy = _name.split("_assemble_")
        if _kind == _dispatch_name(_cls) and _policy not in ("default", "one_step", "atp_dependent"):
            mechanism(_cls, f"indra_{_policy}")(_indra(_policy))
