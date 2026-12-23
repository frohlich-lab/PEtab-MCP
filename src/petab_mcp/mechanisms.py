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
from fractions import Fraction
from itertools import combinations, count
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
    time,
)

from .errors import MechanismError
from .influence import (
    Network,
    _chained,
    _written_out,
    alone,
    complete,
    feeders,
    given_back,
    network,
)
from .regulation import RECORDED, _observables
from .statements import (
    JOIN,
    REGULATOR_NAME,
    Composed,
    PopulationTransition,
    name_key,
    named_agents,
    rows_key,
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
    #: The rows one joint binding builds with this one (:data:`statements.JOIN`), its own among
    #: them, all sharing its rules and parameters; empty for a row bound alone.
    joint: tuple[str, ...] = ()
    #: For the row a coarse-grained chain ends with, the drivers of its reaction its rate reads
    #: (:func:`_coarse_grained`), by kind, each agent's JSON: signed and traced
    #: (:func:`statements.row_regulators`).
    implied: dict[str, list[dict]] = field(default_factory=dict)
    #: For that row, every agent driving its reaction, read or not, each ``{"agent", "rows",
    #: "sign"}``: the rows it drives it by and their sign, None where their paths support both.
    drivers: tuple[dict, ...] = ()
    #: For that row, whether its chain makes too many forms to follow
    #: (:attr:`influence.Network.large`): its drivers unsigned, no row refused for want of a path.
    unfollowed: bool = False
    #: For that row, the rows folded into its rate, in the binding's order.
    folded: tuple[str, ...] = ()
    #: For that row, the rows composed into its reaction (:func:`_readings`), in the binding's
    #: order.
    steps: tuple[str, ...] = ()
    #: For that row, the reaction the chain's rows compose into (:func:`_one_reaction`), where it
    #: is not its own statement's: what its net rate is the rate of (:func:`regulation.net_rate`),
    #: :meth:`statements.Composed.to_json`.
    reaction: dict = field(default_factory=dict)
    #: For that row, the forms the chain folds away, each ``{"agent", "any"}``: what its rows
    #: fold away (:func:`_folded_forms`), which no other row, readout or seed may take or make;
    #: or, with ``"amount"``, a molecule folded out of the rule and read nowhere, which none may
    #: make or take away, nor seed at what the conditions set (:func:`refuse_unfolded`).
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
        f"{instead} A rate that reads an amount or `time` is a written mechanism (a scheme's "
        "`amount(<pattern>)`, or a joint binding's `rate`)"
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
    "A joint binding's `rate` reads a role by its bare name, already its amount, and takes no "
    "`amount()`."
)
IN_SCHEME = (
    "A `scheme`'s rate reads an amount only as `amount(<pattern>)`, a role's too."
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
    """Compile a mechanism the agent wrote: of one row, a ``scheme``, its rules as written
    (:func:`schemes.compile_scheme`); of the rows a joint binding joins (``statement_type``
    ``Phosphorylation+Phosphorylation``), a ``rate`` for the one reaction they coarse-grain to.

    That is the reaction of the row joined last, by its ``based_on`` entry, or the one its steps
    compose into (:func:`_coarse_grained`), and the rate is a COEFFICIENT that BioNetGen multiplies
    by the amount of all the reaction takes, so a rate that stays non-negative can never drive an
    amount negative, and by nothing else: a catalyst is in it where the rate reads it, else in its
    constant. The rate names the statements' roles (``enz``, ``sub``, ``source``...), each the
    amount of that agent as its statement writes it, by its statement's position (``enz_0``) or
    bare where the rows fill it alike, a list role by its item's first (``obj_from_0_1``); the
    definition's ``parameters``, each minted as ``<prefix>_<name>`` (and shared by a row's binding,
    :func:`bind`); ``time``; exp, log, sqrt, and ``piecewise(value, condition, ..., otherwise)``,
    its conditions comparisons over the same names (:func:`_piecewise`). A scheme declares the
    constants its rates name the same way.

    Each row is a step of the reaction or driven by what the rate reads (RAF); and each driver the
    rate reads is the regulator of that reaction the chain implies, which the reaction's net rate
    signs.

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
    base_key = (types[-1], definition.get("based_on", INDRA_DEFAULT))
    if len(types) == 1 and (definition.get("rate") or definition.get("reaction")):
        from .schemes import describe

        try:
            shown = describe(*base_key, library).splitlines()[0]
        except MechanismError:
            shown = ""
        raise MechanismError(
            f"{policy!r} gives a `{'rate' if definition.get('rate') else 'reaction'}` for one row, "
            f"which takes a `scheme`: its rules whole, the rate after `@` reading each amount as "
            "`amount(<role>)`" + (f" (start from {base_key[1]!r}: `{shown}`)" if shown else "")
            + ". A `rate` is for the rows a joint binding joins")
    if len(types) > 1 and definition.get("scheme"):
        raise MechanismError(
            f"{policy!r} gives a scheme for {stmt_type}, but a binding joining rows folds "
            f"them into a `rate` on the reaction of the row joined last (`based_on` an entry "
            f"of {types[-1]}): write a rate, or bind the rows apart, each with a scheme of its "
            "own")
    needs = "scheme" if len(types) == 1 else "rate"
    if not definition.get(needs):
        raise MechanismError(f"{policy!r} gives no `{needs}`")
    if len(types) > 1:
        roles += [f"{r}_{i}" for i, t in enumerate(types) for r in statement_roles(t)]
    amounts = "a role (`sub`)" if len(types) > 1 else "`amount(<pattern>)`"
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
    if len(types) == 1:
        from .schemes import compile_scheme

        return compile_scheme(definition, problem_ids)
    if base_key not in library:
        raise MechanismError(f"no mechanism {base_key} to base {policy!r} on")
    if getattr(library[base_key], "scheme", None):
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
        written_rows: tuple[Statement, ...], model: pysb.Model, prefix: str
    ) -> Emission:
        chain, drivers, folded, composed, forms, steps, kept, back, net = _coarse_grained(
            written_rows, prefix, model, definition.get("reaction"))
        stmt, mint = chain[-1], prefix.replace(JOIN, "_")
        # The base's own parameters go unused once re-rated; kept apart from the written ones.
        try:
            emitted = base(stmt, model, f"{mint}_base")
        except MechanismError as exc:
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
                + "; a role holding several agents is read by position (`obj_from_0`)"
            )
        from .constraints import _subject
        from .statements import taken_and_made

        rule = model.rules[emitted.rules[0]]
        # The base's reaction, re-rated or the steps composed into it, turns the states the
        # row turns: not a binding alone (`indra_interactions_only`'s `K + S >> K:S` for a
        # phosphorylation).
        if (_turns(stmt) or isinstance(stmt, (IncreaseAmount, DecreaseAmount))) and (
                _unbonded(rule.reactant_pattern) == _unbonded(rule.product_pattern)):
            raise MechanismError(
                f"binding {prefix!r}: its mechanism is based on {base_key[1]!r}, whose "
                f"reaction makes none of what row {prefix.split(JOIN)[-1]!r} claims: base it "
                "on an entry that builds that reaction (`list_mechanisms`)")
        if composed is not None:
            if base_key[1] == RELEASE and (held := next((
                    (a, c.agent) for a in taken_and_made(written_rows[-1])[0]
                    for c in a.bound_conditions if c.is_bound), None)):
                raise MechanismError(
                    f"binding {prefix!r}: its mechanism is based on {base_key[1]!r}, which "
                    f"lets go the {held[1].name} of `{_agent_said(held[0])}`, and row "
                    f"{prefix.split(JOIN)[-1]!r} does not say so for a step to be composed "
                    f"into it: write {held[1].name} among what it makes "
                    f"(`{_agent_said(held[0])} -> {held[1].name}`), based on "
                    f"{INDRA_DEFAULT!r}")
            _rebuild(rule, model, composed)
            # A step turning something else into what is degraded uses up what that is bound to.
            rule.delete_molecules = rule.delete_molecules and any(
                a.name == chain[-1].obj.name for a in composed.takes)
        # BioNetGen multiplies the rate by what the rule takes: no enzyme among it, read or not.
        by = [] if (own := _subject(stmt)) is None else [own]
        folded = folded | {_n(x.name) for x in by}
        _fold(rule, folded | {_n(x.name) for x in _molecules(by)})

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
                _n(m.name) for a, e in makes if e > 0 for m in _molecules([a])} - {
                _n(m.name) for m in _molecules(takes)})):
            raise MechanismError(
                f"binding {prefix!r}: its rate reads {only[0]}, which its steps compose away: the "
                f"reaction makes {only[0]} and takes "
                f"{', '.join(sorted({a.name for a in takes})) or 'nothing'}, so that read is of its "
                "own product, absent until it runs. Read what the reaction takes, or bind the rows "
                "apart"
            )

        own_of = _own(written_rows, chain, _roles(written_rows)[0], kept, steps, takes)
        role = partial(_role_of, agents.items())

        def by_role(x: Agent, others=()) -> str:
            also = "".join(f", or {_agent_said(y)} by its (`{r}`)" for y in others
                           if (r := role(y)) and _form(y) != _form(x))
            return (f"read it by its role (`{r}`){also}, or bind the row apart" if (r := role(x))
                    else "no role holds it: bind the row apart")

        given = given_back(written_rows)

        # A step's catalyst, left to the constant or read, feeds nothing back.
        _refuse_fed_back(prefix, [(i, x) for i, s_ in enumerate(chain[:-1]) for x in (
            None if i in steps else _subject(s_),
            *([] if i in back else _feeding(i, chain, given))) if x is not None],
            takes, makes, own, written_rows[-1])
        # A driver of a molecule the reaction has drives it in the form the reaction has it.
        here = {_form(x) for x in [*named_agents(stmt), *takes, *(x for x, _ in makes)]}
        clashing = [a for a, *_ in drivers if _n(a.name) in present and _form(a) not in here
                    and not any(_one(a, t) for t in _molecules(takes))]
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
        for agent, _, sign in drivers:
            if _n(agent.name) not in present and _form(agent) in read_by:
                stated.setdefault(RECORDED[sign], []).append(agent)
        # A row is a step of the reaction, or on a trail to it from what the rate reads
        # (:meth:`influence.Network.stands_for`), entering at a row by what it acts by
        # (:func:`_own`). A drain, which no trail leads on from, is driven where that is read; a row
        # acting by nothing of its own, where one making what it takes is. What acts, not used up,
        # stands for no row making it as it acts (M{pS1} for `K phosphorylates M at S1`).
        asked = {_form(x): x for xs in (agents.values(), *own_of.values()) for x in xs}
        paths = {form: net.stands_for(x) for form, x in asked.items()}
        drains = {k for k, of in own_of.items() if not any(k in paths[_form(x)] for x in of)}
        acting = _chained(tuple(map(deepcopy, written_rows)))

        def carried(xs: list[Agent]) -> set[int]:
            led = set()
            for x in xs:
                by = {k for k, of in own_of.items() if any(_form(y) == _form(x) for y in of)} or {
                    k for k, of in own_of.items() if _n(x.name) not in present
                    and any(y.name == x.name for y in of)}
                led |= by & drains
                for k in by:
                    acts = [y for y in named_agents(acting[k]) if y.name == x.name
                            and not any(_one(t, y) for t in taken_and_made(acting[k])[0])]
                    led |= {i for i in paths[_form(x)].get(k, ()) if i in by or not any(
                        _feeds(_given(*_bound_both(written_rows[i])), y) for y in acts)}
            while grew := {k for k, of in own_of.items() if not of
                           and feeders(written_rows, k).keys() & led} - led:
                led |= grew
            return led

        # What a folded step uses up, read, keeps the amount the rate follows: one no other row
        # may make, its loss folded away.
        forms = [{**f, "read": True} if f.get("amount") and _n(
            Agent._from_json(f["agent"]).name) in read_names else f
            for f in _but_sources(forms, [
                x for of in own_of.values() for x in of if any(
                    _n(x.name) in v for v in given.values()) or not any(
                    _one(m, x) for row in written_rows[:-1] for m, e in taken_and_made(row)[1]
                    if e > 0)])]
        led = carried([agents[s.name] for s in value.free_symbols if s.name in agents])
        if apart := sorted(own_of.keys() - steps - led):
            k = apart[0]
            # Not one the binding folds away, which no rule makes (F6P after `G6P -> F6P`).
            within = {_form(Agent._from_json(f["agent"])) for f in forms if not f.get("amount")}
            of = {form: x for form, x in asked.items() if form not in within and k in carried([x])}
            of = [x for x in own_of[k] if _form(x) in of] or [*of.values()]
            raise MechanismError(
                f"binding {prefix!r}: row {rows[k]!r} folds into the rate of row {rows[-1]!r} "
                "with nothing carrying its effect: "
                + (f"{_agent_said(of[0])}, an input of it, is read nowhere: " + by_role(of[0], of)
                   if of else "it acts by nothing the rate could read: bind it "
                   + (f"and the rows making or taking {gone[0]} " if (gone := [
                       x.name for x in [*own_of[k], *_changes(written_rows[k])]
                       if x.name in {n for n, *_ in within}]) else "") + "apart"))
        # What folded rows change that the rule neither holds nor reads (MEK of RAF -> MEK -> ERK
        # read nowhere, a GEF two hops up) is no longer followed: nothing else may make or take it
        # away, and the form the last row asks of it, which no rule asks for now, is its start one.
        # What it takes is composed away, not folded out: it asks no form of a catalyst, nor of
        # one going round (E{pS1} of `E{pS1} + S -> ES`, `ES -> E{pS1} + P`), as `by E{pS1}`.
        asks = {_n(a.name): a for a in named_agents(stmt)
                if not any(t.name == a.name for t in taken_and_made(stmt)[0])
                and _n(a.name) not in {_n(n) for n in kept}}
        bonds = {frozenset({_n(m.name), _n(bc.agent.name)}) for s_ in chain[:-1]
                 for m, e in taken_and_made(s_)[1] if e > 0 for bc in m.bound_conditions
                 if bc.is_bound}
        unfollowed = sorted(folded - present - read_names)
        if off := [asks[name] for name in sorted(folded - present)
                   if name in asks and _form(asks[name]) not in read_by
                   and _off_default(model, asks[name], bonds)]:
            raise MechanismError(
                f"binding {prefix!r}: row {rows[-1]!r} asks for `{_agent_said(off[0])}`, which its "
                "rate reads nowhere, so its reaction would run without that form: " + (
                    f"read it by its role (`{r}`)" if (r := role(off[0])) else
                    "no role holds it: bind the rows apart")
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
        # Its own name, so a row stating what the chain's end strips to (`MEK phosphorylates ERK`)
        # builds INDRA's rule of its own. INDRA builds it exported, into no module's globals for
        # PySB to rename it in.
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
            implied={kind: [a.to_json() for a in given] for kind, given in stated.items()},
            drivers=tuple({"agent": a.to_json(), "rows": by, "sign": sign}
                          for a, by, sign in drivers),
            unfollowed=net.large,
            folded=tuple(rows[:-1]),
            steps=tuple(rows[i] for i in sorted(steps)),
            reaction=composed.to_json() if composed is not None else {},
            folded_forms=tuple(forms),
        )

    policy_fn.indra_policy = getattr(base, "indra_policy", "default")
    return policy_fn


def _unbonded(side: pysb.ReactionPattern) -> Counter:
    """The molecules of a rule's ``side``, each in the states it writes, whatever they bond."""
    from .overlap import _split

    return Counter((mp.monomer.name, frozenset(
        (site, state) for site, value in mp.site_conditions.items()
        if (state := _split(value)[0]) is not None))
        for cp in side.complex_patterns if cp is not None for mp in cp.monomer_patterns)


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
    whose rows carry its policy and parameter binding alike and are built once for it.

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
                **({} if i == at[-1] else {"implied": {}, "folded": (),
                                           "steps": (), "reaction": {}, "folded_forms": ()}),
            )
    return model, _with_copies(model, emissions), agents, added


def _with_copies(model: pysb.Model, emissions: list[Emission]) -> list[Emission]:
    """``emissions``, each rule of ``model`` degrading a receptor and letting its partners go
    written twice where a `nondepleting` row binds it: free of that ligand, and bound to the copy
    the row made of it, which goes with the receptor instead of joining the free ligand."""
    of: dict[str, str] = {}  # each second rule: the one it was written from
    for occupy in (model.rules[e.rules[0]] for e in emissions
                   if e.entry == ("Complex", "nondepleting")):
        receptor, ligand = occupy.product_pattern.complex_patterns[-1].monomer_patterns
        (mine,), (theirs,) = ([s for s, v in mp.site_conditions.items() if v == 1]
                              for mp in (receptor, ligand))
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


def _units(rows: list[tuple]) -> list[tuple]:
    """``rows`` as they are built, ``(statement, policy, prefix, positions)``: a row bound alone as
    itself, and the rows of one joint binding once, their statements in its order under its key."""
    at = {(row[2], row[4]): i for i, row in enumerate(rows)}
    units, seen = [], set()
    for i, (stmt, policy, prefix, _, joint) in enumerate(rows):
        if not joint:
            units.append((stmt, policy, prefix, (i,)))
        elif joint not in seen:
            seen.add(joint)
            members = tuple(at[(p, joint)] for p in joint.split(JOIN))
            over = tuple(rows[j][0] for j in members)
            units.append((over, policy, joint, members))
    return units


#: The statements a chain reads as control: each changes an activity, which drives the row after it
#: as an input of that row's rate. Any other statement a chain folds is a conversion, a step of the
#: reaction it feeds (:func:`_one_reaction`).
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


def _links(a: Statement, b: Statement) -> set[str]:
    """How ``a`` drives ``b``, a link of a causal chain: ``"catalyst"`` where it changes the agent
    that drives ``b``, its catalyst or the enzyme of a self-modification
    (:func:`constraints._subject`), as ``RAF phosphorylates MEK`` drives ``MEK{p} phosphorylates
    ERK``; ``"takes"`` where it makes an agent ``b`` takes (``A -> B`` before ``B -> C``);
    ``"input"`` where a control row acts on a state ``b`` turns too. All need the forms to agree but
    for the states ``a`` changes: inhibiting E in the nucleus drives no row of E in the cytoplasm.
    """
    from .constraints import _subject
    from .statements import taken_and_made

    driver, out = _subject(b), set()
    given = [(x, c or set()) for x, c in _given(*_bound_both(a))]
    if driver is not None and any(x.name == driver.name and _compatible(x, driver, c) for x, c in [
            *given, *((x, set()) for x in taken_and_made(a)[0])]):
        out.add("catalyst")
    # A control row turns one state and a binding holds its members back, so what they turn drives
    # ``b`` in either value; a step feeds it only what it makes, as made (a kinase and phosphatase
    # of one site act side by side).
    either = isinstance(a, (*_CONTROL, Complex))
    if any(x.name == t.name and _compatible(x, t, c if either else set()) for x, c in given
           for t in taken_and_made(b)[0]):
        # A control row on the state ``b`` turns too drives it as an input, feeding it nothing
        # (cetuximab before EGF's activation of EGFR, a GEF before a GAP).
        out.add("input" if isinstance(a, _CONTROL) and _turn(a)[1] in _turns(b).get(
            _turn(a)[0], {}) else "takes")
    return out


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


def _compatible(x: Agent, y: Agent, moved: set[tuple]) -> bool:
    """Whether ``x`` and ``y`` may be one form: no state both write differs, nor a partner one has
    bound the other has free (:func:`_states`), but for ``moved``."""
    fx, fy = _states(x), _states(y)
    return all(fx[k] == fy[k] for k in (fx.keys() & fy.keys()) - moved)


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
    (a move of ``M{!X}``), or a degradation lets go; a transphosphorylation's, its enzyme's partner
    alone, the agent it modifies."""
    from .statements import _products, _reactants

    if isinstance(stmt, Transphosphorylation):
        return [stmt.enz.bound_conditions[0].agent] if stmt.enz.bound_conditions else []
    taken, made = _reactants(stmt), [agent for agent, _ in _products(stmt)]
    if isinstance(stmt, DecreaseAmount):  # what it lets go
        made += [bc.agent for bc in stmt.obj.bound_conditions if bc.is_bound]
    return [*taken, *made, *(bc.agent for x in made for bc in x.bound_conditions if bc.is_bound
                             and not any(t.name == x.name and any(
                                 b.is_bound and b.agent.name == bc.agent.name
                                 for b in t.bound_conditions) for t in taken))]


def _coarse_grained(
    over: tuple[Statement, ...], prefix: str, model: pysb.Model, reaction: str | None = None
) -> tuple[tuple[Statement, ...], list[tuple[Agent, list[str], int | None]], set[str],
           Composed | None, list[dict], set[int], set[str], set[int], Network]:
    """The rows of joint binding ``prefix`` as one rate law reads them (:func:`_roles`): those on
    the way through the last row's reaction composed into one reaction (:func:`_readings`), the
    rest driving it, a control row (:data:`_CONTROL`) left off what it acts on, its subject an
    input, a row changing a catalyst folded away with it (MEK of RAF -> MEK -> ERK). ``reaction``
    picks among the reactions the rows admit, the whole by default. Returns the statements; the
    drivers, ``(agent, rows, sign)``, each with the rows it drives the reaction by and the sign it
    does (:meth:`influence.Network.sign`; None where both); the molecules folded away; the composed
    reaction, ``None`` where none; the forms folded away (:func:`refuse_unfolded`); the composed
    rows; what goes round the reaction; the ways back (:func:`_roles`); and the rows' network.
    Refused: a twin (:func:`_refuse_twin`), a conversion half written
    (:func:`_refuse_half_written`), a molecule made where the chain does not place it
    (:func:`_refuse_placed_apart`), a row no path leads from, rows that are not one reaction
    (:func:`_one_reaction`), and a ``reaction`` they do not admit."""
    from .constraints import _subject
    from .statements import taken_and_made

    end = len(over) - 1
    rows = prefix.split(JOIN)
    _refuse_twin(over, rows)
    _refuse_half_written(over, rows)
    _refuse_placed_apart(over, rows, model)
    back, driving = _roles(over)
    aside = set(back)
    if reaction is None:
        route, composed, kept = _reading(over, rows, aside)
    else:
        from .notation import NotationError, parse

        starts = _start_locations(over)
        try:
            given = Statement._from_json(parse(f"r: {reaction}")["statement"])
        except NotationError as exc:
            raise MechanismError(
                f"binding {prefix!r}: its `reaction` {reaction!r}: {exc}") from None
        if not (readings := _readings(over, rows, aside)):
            _reading(over, rows, aside)  # refused as the whole is
        if not isinstance(given, Conversion) or not (pick := next((
                r for r in readings if _is_reading(given, r[2], starts)), None)):
            named = {a.name for a in given.agent_list() if a is not None}
            raise MechanismError(
                f"binding {prefix!r}: its `reaction` {reaction!r} is none its rows admit: "
                + "; ".join(f"`{_said_reaction(r[2], starts)}`" + (
                    f" (rows {', '.join(repr(rows[i]) for i in sorted(r[0]))} driving it, "
                    "each partner read)" if r[0] else "") for r in readings) + (
                    "; it names none of their molecules: a `reaction` holds for every binding "
                    "its mechanism serves, so give this binding a mechanism of its own"
                    if not named & {
                        a.name for st in over for a in st.agent_list() if a is not None}
                    else ""))
        _, route, composed, kept = pick
    steps = set(route) - {end}
    composed = composed if steps else None
    net = network(over, rows, composed, frozenset(steps))
    # A step turns with the reaction, whatever paths of the rows built alone say (b of `K binds S`,
    # `K{!S} -> K{~S} + S{pS1, ~K}`, its bond turned back); a way back with no subject is the
    # constant's (`FS -> F + S{-pS1}` of `F + S{pS1} -> FS` beside `K phosphorylates S at S1`).
    if loose := [p for i, p in enumerate(rows) if i not in net.leads | steps
                 and not (_subject(over[i]) is None and any(
                     k in net.leads | steps for k in back.get(i, ())))]:
        raise MechanismError(
            f"binding {prefix!r}: a rate re-rates the reaction of the row it joins last and folds "
            f"in the others, each driving it, but no path leads from {loose} to what row "
            f"{rows[-1]!r} makes: each row built alone, no rule of theirs leaves what a rule on "
            "the way to it reads, but by undoing it. " + (
                _form_missed(over, rows, [rows.index(p) for p in loose])
                or "Join the row the chain ends in last") + ", or bind them apart")
    out = _read(over, back)
    if not steps:
        out = (*out[:end], _written_out(deepcopy(out[end])))
    forms = _folded_forms(over, out, rows, driving, steps, aside, composed, kept)

    folded = {_n(x.name) for s in over[:-1] for x in _changes(s)}
    # What drives the reaction, each by the rows it takes part in: those it catalyses, as they
    # write it, else under its name; the steps and the last row where it goes round them, and a way
    # back with no subject it goes round; those off the reaction's way taking it, of a molecule the
    # reaction has only a binding (S of `S binds S` before `K phosphorylates S{~S}`).
    takes, makes = taken_and_made(composed or out[end])
    has = {a.name for a in _molecules([*takes, *(x for x, _ in makes)])}
    cycled = {n for (g, _), v in given_back(over).items() if g in aside for n in v} - {
        _n(n) for n in has}
    taken = {a.name for i in (*steps, end) for a in taken_and_made(over[i])[0]} - set(kept)
    by = [c if (c := _subject(s)) is not None and not (i in steps and any(
        t.name == c.name for t in _changes(s))) else None for i, s in enumerate(out)]
    drivers = []
    for form, x in {_form(a): a for s in out for a in named_agents(s)}.items():
        as_ = {j for j, c in enumerate(by) if c is not None and _form(c) == form} or {
            j for j, c in enumerate(by) if c is not None and c.name == x.name and x.name not in has}
        as_ |= {j for j, s in enumerate(out) if (
            x.name in kept if j in steps | {end} else j in aside and _n(x.name) in cycled
            and _subject(s) is None) and any(t.name == x.name for t in taken_and_made(s)[0])}
        beside = [(j, s) for j, s in enumerate(out) if j not in steps | aside | {end} and (
            x.name not in has or _binds(s, x))]
        alike = {j for j, s in beside if any(_form(a) == form for a in named_agents(s))}
        any_ = {j for j, s in beside if any(_one(a, x) for a in named_agents(s))}
        # By the rows writing it alike, else by those taking it in any form (I{-pT14} read as I);
        # one the reaction takes, only as those rows see more of it.
        if ways := next((got for by_ in (as_ | alike, any_) if (
                got := net.stands_for(x).keys() & by_)), None):
            drivers.append((x, [rows[j] for j in sorted(ways)],
                            net.sign(x, set(ways) if x.name in taken else None)))
    return (tuple(out), drivers, folded, composed, forms, steps, kept if steps else set(), aside,
            net)


def _form_missed(over: tuple[Statement, ...], rows: list[str], loose: list[int]) -> str:
    """The form to write where a row of ``loose``, rows of a chain ``over`` driving nothing, leaves
    a molecule in a state another row takes it in or acts in unwritten (C of `F inhibits C`, `C ->
    B`; BAD of `AKT phosphorylates BAD`, `BAD binds BCL2`, in either), nearest the last row first;
    else :func:`_form_unmet`."""
    from .constraints import _subject
    from .statements import taken_and_made

    end = len(over) - 1
    far = _far({(i, j): _links(over[i], over[j])
                for i in range(end) for j in range(end + 1) if i != j}, end)

    def in_(t: Agent, x: Agent, keys: set[tuple]) -> Agent | None:  # as ``x`` is in all of ``keys``
        if not keys <= _states(x).keys():
            return None
        out = _with_facets(t, x, {k for k in keys if k[0] != "bond"})
        out.bound_conditions += [b for b in x.bound_conditions
                                 if ("bond", _n(b.agent.name)) in keys]
        return out

    for i, j in sorted(((i, j) for i in loose for j in range(end + 1) if i != j),
                       key=lambda ij: (far[ij[1]], far[ij[0]], ij)):
        taken, made = _bound_both(over[i])
        acts = [s] if (s := _subject(over[j])) is not None else []
        for (m, keys), t in _product(_given(taken, made), [*acts, *taken_and_made(over[j])[0]]):
            if keys is None or m.name != t.name or not _compatible(m, t, set()):
                continue
            asks = {k for k in keys - _states(t).keys()
                    if k not in _turns(over[j]).get(t.name, {})}
            kinds = [k[1] for k in _states(t) if k[0] == "activity"]
            if kinds and any(k[0] == "activity" for k in asks):
                return (f"Rows {rows[i]!r} and {rows[j]!r} write {t.name}'s "
                        f"`{next(k[1] for k in asks if k[0] == 'activity')}` and `{kinds[0]}` "
                        "activities: write one activity for both")
            if not asks:
                continue
            after, before = m, next(x for x in taken if x.name == m.name)
            if isinstance(over[i], _CONTROL):  # what a control row turns acts active
                after, before = (m, None) if _turn(over[i])[2] else (before, None)
            forms = [_agent_said(x) for y in (after, before)
                     if y is not None and (x := in_(t, y, asks)) is not None]
            verb = "acts as" if acts and t is acts[0] else "takes"
            return (f"Row {rows[j]!r} {verb} `{_agent_said(t)}` whichever state row {rows[i]!r} "
                    f"leaves it in: write the one it {verb} (`{'` or `'.join(forms)}`)")
    return next((x for i in sorted(loose, key=lambda i: far[i])
                 if (x := _form_unmet(over, rows, i))), "")


def _form_unmet(over: tuple[Statement, ...], rows: list[str], i: int) -> str:
    """The form to write where a conversion, row ``i`` of a chain ``over``, makes what another row
    takes in another (ASP made where it starts, taken from the mitochondria), or takes unwritten
    what it turns it to (`S -> S{@nucleus}` where S starts there); else empty."""
    from .statements import taken_and_made

    taken, given = taken_and_made(over[i])
    made = [(m, _states(m)) for m, e in given if e > 0 and isinstance(over[i], Conversion)]
    for j, s in enumerate(over):
        for t, (m, new) in _product(taken_and_made(s)[0], made):
            if j != i and t.name == m.name and {
                    kv for kv in _states(t).items() if kv[1]} - new.items() and not any(
                    _one(x, t) for x in taken):
                return (f"Row {rows[i]!r} makes `{_agent_said(m)}`, which row {rows[j]!r} takes as "
                        f"`{_agent_said(t)}`: write one form for both")
    for t, (m, new) in _product(taken, made):
        if t.name == m.name and any(k[0] != "bond" for k in new.keys() - _states(t).keys()):
            return f"Write the state or location row {rows[i]!r} takes `{_agent_said(t)}` in"
    return ""


def _own(written: tuple[Statement, ...], read: tuple[Statement, ...], back: dict[int, set[int]],
         kept: set[str], steps: set[int], takes: list[Agent]) -> dict[int, list[Agent]]:
    """What each row of a chain but the last, as ``read`` reads it (:func:`_as_read`), acts by, one
    of which the rate must read: its subject; else what it takes that no other row makes, but,
    beside another, one a further row reads bound to or free of the rest, which it acts on (RAF of
    `sorafenib binds RAF`, read as ``RAF{~sorafenib}``), or, off the reaction's ``steps``, one going
    round it (``kept``; E of `E + S2 -> ES2`). Left out where the constant stands for the row: a
    way back (``back``, :func:`_roles`) with no subject, but for what goes round it (F of `F +
    S{pS1} -> FS`, `FS -> F + S{-pS1}`), and a row only turned back, off the reaction, by what it
    ``takes`` too (X, not S, of `S + X -> SX`, `SX -> S + X` beside `S -> P`)."""
    from .constraints import _subject
    from .statements import taken_and_made

    round_, found = {n for v in given_back(written).values() for n in v}, {}

    def bound(k: int) -> bool:  # takes something bound, which a row makes
        return any(b.is_bound for t in taken_and_made(read[k])[0] for b in t.bound_conditions)

    for k in sorted(range(len(read) - 1), key=lambda k: (k not in back, bound(k), k)):
        if (c := _subject(row := read[k])) is not None:
            found[k] = [c]
            continue
        names = {t.name for t in taken_and_made(row)[0]}
        # A way back makes nothing anew, but one acting by something is a source beside the others.
        fed = {n for i, by in feeders(written, k).items() for n in by
               if i not in back or i in found}
        own = [a for a in (row.obj_from if isinstance(row, Conversion) else row.real_agent_list())
               if a.name in names and _n(a.name) not in fed]
        if k in back:
            if own := [a for a in own if _n(a.name) in round_]:
                found[k] = own
            continue
        acted = {a.name for j, s in enumerate(written) if j != k for a in named_agents(s)
                 for b in a.bound_conditions if b.agent.name in names - {a.name}}
        acted |= kept if k not in steps else set()
        found[k] = [a for a in own if a.name not in acted] or own
        if any(k in of and not {i, *of} & steps for i, of in back.items()):
            found[k] = [a for a in found[k] if all(t.name != a.name for t in takes)]
            if not found[k]:
                del found[k]
    return found


def _but_sources(forms: list[dict], inputs: list[Agent]) -> list[dict]:
    """``forms`` (:attr:`Emission.folded_forms`) but the plain molecule of each of ``inputs``: its
    source is outside the chain, which folds away only the states it makes it in (E of ``E + S ->
    ES``, ``ES -> E + P``; S{-pS1} of ``ES -> E + S{pS1}``; not B of `A -> B by B`)."""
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


def _form(agent: Agent) -> tuple:
    """``agent`` as one input of a chain: its name and the states and partners it is written with,
    so ``D{pS10}`` and ``D`` are two."""
    return (agent.name, tuple(sorted(_facets(agent).items())),
            tuple(sorted((b.agent.name, b.is_bound) for b in agent.bound_conditions)))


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
    return {(m.name, k, v) for m, turned in _given(*_bound_both(stmt))
            for k, v in _states(m).items() if turned is None or k in turned}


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
    row forms: what a seed of it, replacing that start, must leave them (:func:`_wanted` has the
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
        keys |= {(x.name, ("bond", _n(bc.agent.name)), True) for bc in x.bound_conditions
                 if bc.is_bound}
        if keys:
            out.append((x, keys))
    return out


def _in_state(x: Agent, *keys: tuple) -> Agent:
    """``x`` in only the states, and bound to only the partners, the ``keys`` (:func:`_forming`)
    name."""
    return _with_facets(Agent(x.name, bound_conditions=[
        BoundCondition(Agent(k[1][1])) for k in keys if k[1][0] == "bond"]), x,
        {k[1] for k in keys if k[1][0] != "bond"})


def _unstarted(over: tuple[Statement, ...], met, model: pysb.Model, steps: set[int]
               ) -> tuple[int, Agent, list[int], bool] | None:
    """A row of a chain ``over`` that never fires, which folded no rule shows: a state it takes or
    is driven by (:func:`_wanted`), each on its own (AKT{pT308, pS473} by two kinases), that no row
    that fires forms, nor is ``met`` (a seed, a rule outside). The row, that form (in each state it
    takes it in that no row forms), the rows forming it, and whether those are only folded beside
    it: what drives the last row's reaction beside its ``steps`` (a kinase folded into its
    phosphatase's rate) forms nothing for it. A control row takes its object in the state it turns
    it from (an inhibition, RAF active), wanted where it does not start so and only a row beside it
    forms that; what control rows only turn off starts on (A{activity:on} beside `C inhibits
    A`)."""
    end, forming = len(over) - 1, [_forming(s) for s in over]
    back = _roles(over)[0]
    beside = {i for i in set(range(end)) - steps if (
        _puts_back(over[i], over[end]) if isinstance(over[i], _CONTROL)
        else i in back)}
    wants = [[(x, key) for x, keys in _wanted(s, model) for key in sorted(keys, key=repr)]
             for s in over]
    if isinstance(over[end], _CONTROL):
        name, k, v = _turn(over[end])
        x, key = deepcopy(_object(over[end])), (name, k, not v)
        x.activity = ActivityCondition(k[1], not v)
        if any(key in forming[i] for i in beside) and _made_new(
                model, Agent(name)).get(k, False) != (not v):
            wants[end].append((x, key))

    def formers(key: tuple, j: int) -> set[int]:
        return {h for h in range(len(over)) if h != j and key in forming[h]}

    offs = {(n, k) for s in over if isinstance(s, _CONTROL) for n, k, v in [_turn(s)] if not v}

    def fed(j: int, x: Agent, key: tuple, fires: set[int]) -> bool:
        return bool((formers(key, j) - (beside if j == end else set())) & fires) or met(
            _in_state(x, key)) or key[:2] in offs and not any(
                key in f or (*key[:2], False) in f and not isinstance(s, _CONTROL)
                for f, s in zip(forming, over))

    fires: set[int] = set()
    while grew := {j for j in set(range(len(over))) - fires
                   if all(fed(j, x, key, fires) for x, key in wants[j])}:
        fires |= grew
    return next(((j, _in_state(x, *dict.fromkeys([key, *(
        k for y, k in wants[j] if y is x and not formers(k, j) and not formers(key, j))])),
                  sorted(by := formers(key, j)), j == end and by <= beside)
                 for j in range(len(over)) if j not in fires
                 for x, key in wants[j] if not fed(j, x, key, fires)), None)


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


def _feeding(i: int, over: tuple[Statement, ...], given: dict) -> list[Agent]:
    """What row ``i`` of a chain ``over`` takes but the catalysts given back to it (``given``,
    :func:`influence.given_back`), a control row without the states it turns back for another
    (:func:`_without_made`): an inhibitor beside an activator acts on the substrate, not on the
    product as the other row makes it. A row binding molecules takes them free of each other (PIP3
    of `PIP3 binds AKT`, or of `PIP3 + AKT -> PIP3{!AKT}`, not the PIP3{!AKT} it makes)."""
    back = [o for o in over if _puts_back(over[i], o)]
    return [_without_made(x, back) for x in _bound_both(over[i])[0]
            if not any(k == i and _n(x.name) in v for (_, k), v in given.items())]


def _puts_back(stmt: Statement, o: Statement) -> bool:
    """Whether control row ``stmt`` turns a state ``o`` turns to another value (an inhibitor
    beside an activator)."""
    return isinstance(stmt, _CONTROL) and any(
        k in (t := _turns(o).get(n, {})) and t[k] != v
        for n, ks in _turns(stmt).items() for k, v in ks.items())


def _refuse_fed_back(key: str, feeding, takes, makes, own: Agent | None, last: Statement) -> None:
    """Refuse a chain ``feeding`` its reaction a form that reaction makes (``makes``) and does
    not take, but its own subject ``own``: its net rate holds its products absent (:mod:`regulation`),
    so no rate shows the sign the chain gives it. By form: ``S{pS1}`` is ``S``'s product.
    ``feeding`` pairs each form with the position of the row it drives the chain by."""
    # Each molecule, whichever member a complex is written from (Q{!Mid} makes Mid{!Q} too).
    # What the last row turns, it makes as it turns it, whatever steps made it before (RAS{!RAF1}
    # of `RAS{gtpbound:on} binds RAF1`, not the RAS{gtpbound:off} of a source).
    makes = [(m, e) for a, e in makes if e > 0 for m in _molecules([a])]
    turned = [(m, c) for m, c in _given(*_bound_both(last)) if c is not None
              and any(x.name == m.name for x, _ in makes)]
    given = [(m, c) for m, c in _given(_molecules(takes), makes)
             if m.name not in {x.name for x, _ in turned}] + turned

    def product(a: Agent) -> bool:  # made, a molecule made new in the state it starts in
        return any(_feeds([(m, c)], a) and (c is not None or _new_may_be(m, a)) for m, c in given)

    if made := [(i, a) for i, a in feeding if product(a)
                and not (own is not None and _form(own) == _form(a))]:
        rows = key.split(JOIN)
        by = " and ".join(dict.fromkeys(f"row {rows[i]!r}" for i, _ in made))
        # Written short of a state the product is in, it takes the product too.
        spell = next((f", or write the state row {rows[i]!r} takes {x.name} in "
                      f"(`{_agent_said(_as_started(deepcopy(x), keys, {}))}`)"
                      for i, x in made for m, _ in makes if m.name == x.name
                      if (keys := {k for k in _facets(m).keys() - _facets(x).keys()
                                   if k[0] in ("mod", "activity", "bond")})), "")
        lasts = {m.name for a, e in _bound_both(last)[1] if e > 0 for m in _molecules([a])}
        step = not any(a.name in lasts for _, a in made)
        maker = "a step of its reaction" if step else f"row {rows[-1]!r}"
        raise MechanismError(
            f"binding {key!r}: " + ", ".join(sorted({_agent_said(a) for _, a in made}))
            + f", which {maker} makes, drives its reaction through {by}, and the "
            "reaction's net rate holds its products absent, so no rate shows the sign the chain "
            "gives it. " + ("Bind the step apart" if step else
                f"Product inhibition needs no row: remove {by}, and read the product in the last "
                "row's own rate by the role holding it (`obj_to`; joined, `obj_to_<row>`, a list "
                "role's item first: `obj_to_<item>_<row>`)"
                if isinstance(last, (Conversion, PopulationTransition)) else
                f"Product inhibition needs no row, and no role of row {rows[-1]!r} reads its "
                f"product: bind {by} apart") + spell
        )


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
                partner.bound_conditions = [BoundCondition(Agent(t.name))]
                partners.append(partner)
                for m, e in made:
                    other = {t.name: b.agent.name, b.agent.name: t.name}.get(m.name)
                    if e > 0 and other and not any(c.agent.name == other
                                                   for c in m.bound_conditions):
                        m.bound_conditions.append(BoundCondition(Agent(other), False))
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
                        freed = [BoundCondition(Agent(c.agent.name), False)
                                 for c in was[0].bound_conditions if c.is_bound]
                    partner.bound_conditions = [BoundCondition(Agent(m.name)), *freed]
                    made.append((partner, 1))
                    for x, y in ((b.agent.name, m.name), (m.name, b.agent.name)):
                        for t in (t for t in taken if t.name == x and not any(
                                c.agent.name == y for c in t.bound_conditions)):
                            t.bound_conditions.append(BoundCondition(Agent(y), False))
        return taken, made
    taken: list[Agent] = []
    made: list[tuple[Agent, int]] = []
    for m in stmt.members:
        others = sorted({o.name for o in stmt.members if o is not m})
        for bound in (False, True):
            x = deepcopy(m)
            x.bound_conditions = [b for b in x.bound_conditions if b.agent.name not in others] + [
                BoundCondition(Agent(o), bound) for o in others]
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


def _binds(stmt: Statement, x: Agent) -> bool:
    """Whether ``stmt`` binds ``x``, as it takes it, making it bound to what it was free of."""
    from .statements import taken_and_made

    return any(_form(t) == _form(x) for t in taken_and_made(stmt)[0]) and any(
        m.name == x.name and any(k[0] == "bond" and _states(m).get(k) for k in c or ())
        for m, c in _given(*_bound_both(stmt)))


def _feeds(given: list[tuple[Agent, set[tuple] | None]], y: Agent) -> bool:
    """Whether what a row gives (:func:`_given`) is ``y`` as another names it: made new, or turned
    to a state ``y`` is written in. Every feed of one row of a chain into another is this one."""
    return any(_one(m, y) and (c is None or bool(c & _states(y).keys())) for m, c in given)


def _partition(over: tuple[Statement, ...], apart: frozenset[int] = frozenset()) -> set[int]:
    """The rows on the way through the last row's reaction: the last; each feeding one of them a
    form it takes, in a state it writes that the row changes, or made new; and each making what
    one of them makes, alike (both new, or turning one state, or one making new in the state the
    other turns: `A -> S{pS1}` beside `K phosphorylates S at S1`). The rest, and the rows
    ``apart``, drive the reaction."""
    end = len(over) - 1
    sides = [_bound_both(s) for s in over]
    taken, given = [t for t, _ in sides], [_given(*side) for side in sides]

    def into(i: int, forms: list[Agent]) -> bool:
        return any(_feeds(given[i], y) for y in forms)

    def alike(i: int, k: int) -> bool:
        return any(_one(m, q) and (c is None and d is None or bool(
            (_states(m).keys() if c is None else c) & (_states(q).keys() if d is None else d)))
            for m, c in given[i] for q, d in given[k])

    on, todo = {end}, [end]
    while todo:
        k = todo.pop()
        for i in sorted(set(range(end)) - on - apart):
            if into(i, taken[k]) or alike(i, k):
                on.add(i)
                todo.append(i)
    return on


#: Beyond these, a binding's ways through are not followed (:func:`_ways_through`).
_MOST_FORMS, _MOST_WAYS = 200, 2000


def _expanded(over: tuple[Statement, ...], route: list[int]) -> tuple[set, dict] | None:
    """The reactions the rules of the ``route`` rows run, each ``(row, taken, made)``, a form its
    name and every state any of them writes (unwritten, the one it starts in), from the forms the
    rows take that none makes and those the model starts in, then, while a row has not run, the
    forms it takes (first a row taking one of those, so E of `E + S -> ES` starts its loop: the
    order decides which forms, so which ways, there are); and each form's molecule. ``None`` past
    :data:`_MOST_FORMS`."""
    starts = _start_locations(over)
    sides = {i: _bound_both(over[i]) for i in route}
    keys: dict[str, set] = {}
    for a in (a for i in route for a in [*sides[i][0], *(x for x, _ in sides[i][1])]):
        keys.setdefault(a.name, set()).update(_states(a))
    agents: dict[tuple, Agent] = {}
    # A mutation every row taking the molecule writes alike, none making it: one made new is that
    # mutant too.
    muts: dict[tuple, set] = {}
    for a in (a for i in route for a in sides[i][0]):
        for k, v in _facets(a).items():
            if k[0] == "mut":
                muts.setdefault((a.name, k), set()).add(v)
    for n, k in ((m.name, k) for i in route for m, turned in _given(*sides[i])
                 for k in turned or () if k[0] == "mut"):
        muts.pop((n, k), None)

    def form(a: Agent, base: Agent | None = None, released: frozenset = frozenset()) -> tuple:
        """``a`` complete: in the states ``base`` is in where ``a`` writes none, but free of the
        partners its row makes apart (``released``: B of `A{!B} -> A + B`), else the ones it
        starts in."""
        out = _with_facets(deepcopy(base) if base is not None else Agent(a.name), a,
                           set(_facets(a)))
        out.bound_conditions = [b for b in out.bound_conditions
                                if ("bond", _n(b.agent.name)) not in _states(a)
                                and b.agent.name not in released] + [
            deepcopy(b) for b in a.bound_conditions]
        for k in sorted(keys.setdefault(a.name, set()) - set(_states(out)), key=repr):
            if k[0] == "mut" and base is None and len(muts.get((a.name, k), ())) == 1:
                out.mutations.append(MutCondition(k[1], k[2], *muts[(a.name, k)]))
        _as_started(out, keys[a.name], starts)
        key = (a.name, tuple(sorted(_states(out).items(), key=repr)))
        agents.setdefault(key, out)
        return key

    def fits(s: tuple, a: Agent) -> bool:
        have = dict(s[1])
        return s[0] == a.name and all(have.get(k) == v for k, v in _states(a).items())

    forms: set[tuple] = set()
    reactions: set[tuple] = set()

    def bonded(f: tuple, up: frozenset) -> list[tuple[list[tuple], frozenset]]:
        """For each bond of form ``f`` to a molecule but ``up`` (those it was reached through),
        the partner's forms (one no row takes or makes, as it starts), with what it is reached
        through."""
        def of(n: str) -> list[tuple]:
            return [s for s in sorted(forms, key=repr) if _n(s[0]) == n
                    and dict(s[1]).get(("bond", _n(f[0])))] or [
                form(Agent(b.agent.name, bound_conditions=[BoundCondition(Agent(f[0]))]))
                for b in agents[f].bound_conditions if _n(b.agent.name) == n]

        return [(of(k[1]), up | {_n(f[0])})
                for k, v in f[1] if k[0] == "bond" and v and k[1] not in up]

    def whole(one: tuple, taken: list[Agent], backs: set[str]) -> Iterator[tuple]:
        """``one`` with, for each bond a form it takes holds, unwritten by its row, of a molecule
        the row does not make back, the partner's forms, and theirs at any depth: the complex used
        up with it, as BioNetGen deletes the species its rule matches (X of A{!X} by `A -> B`; A
        of `A binds B`, `B{!A} binds C` before `C{!B} -> P`)."""
        def grow(have: tuple, more: list) -> Iterator[tuple]:
            if not more:
                yield have
                return
            for add in _product(*(c for c, _ in more)):
                yield from grow((*have, *add), [x for p, (_, up) in zip(add, more)
                                                for x in bonded(p, up)])

        yield from grow(one, [x for t, f in zip(taken, one) if f[0] not in backs
                              for x in bonded(f, frozenset(k[1] for k in _states(t)
                                                           if k[0] == "bond"))])

    def expand() -> bool:
        grew = True
        while grew:
            grew = False
            for i in route:
                taken, made = sides[i]
                backs = {m.name for m, e in made if e > 0}
                gone = [BoundCondition(Agent(over[i].obj.name), False)
                        ] if isinstance(over[i], DecreaseAmount) else []
                for these in (
                        these for one in _product(*[
                            [s for s in sorted(forms, key=repr) if fits(s, t)] for t in taken])
                        for these in whole(one, taken, backs)):
                    used, out = set(), []
                    for m, _ in (x for x in made if x[1] > 0):
                        j = next((j for j, t in enumerate(taken)
                                  if t.name == m.name and j not in used), None)
                        used.add(j)
                        out.append(form(m, agents[these[j]] if j is not None else None,
                                        frozenset(x.name for x, e in made if e > 0 and x is not m)))
                    if gone:  # what it is bound to beside what the row writes is let go
                        out += [form(Agent(x[0], bound_conditions=gone), agents[x])
                                for x in these[len(taken):]]
                    r = (i, tuple(sorted(these, key=repr)), tuple(sorted(out, key=repr)))
                    if r[1] != r[2] and r not in reactions:
                        reactions.add(r)
                        grew |= not set(out) <= forms
                        forms.update(out)
            if len(forms) > _MOST_FORMS:
                return False
        return True

    def unmade(t: Agent, i: int) -> Agent:
        """``t``, which row ``i`` takes, as the other rows find it before turning it: IKB{!NFKB}
        of `IKK phosphorylates IKB at S32` before `IKB{pS32, !NFKB} is degraded`."""
        out, left = deepcopy(t), [j for j in route if j != i]
        while found := next(((j, c & _states(out).keys()) for j in left
                             for m, c in _given(*sides[j]) if c and _one(m, out)
                             and c & _states(out).keys()), None):
            j, turned = found
            left.remove(j)
            was = next(x for x in sides[j][0] if x.name == t.name)
            out = _with_facets(out, was, {k for k in turned if k[0] != "bond"} | set(_facets(was)))
            out.bound_conditions = [b for b in out.bound_conditions if (
                "bond", _n(b.agent.name)) not in turned | set(_states(was))] + deepcopy(
                was.bound_conditions)
        return out

    made_any = [m for i in route for m, e in sides[i][1] if e > 0]
    pure = {form(t) for i in route for t in sides[i][0]
            if not any(_one(m, t) for m in made_any)}
    # The form the model starts a molecule in, where no row makes it new (S of `K phosphorylates
    # S at S1` when another row puts S{pS2} back unphosphorylated at S1).
    new = {m.name for i in route for m, e in sides[i][1]
           if e > 0 and m.name not in {t.name for t in sides[i][0]} and _as_model_starts(m, starts)}
    forms |= pure | {form(Agent(n)) for n in {t.name for i in route for t in sides[i][0]} - new}
    if not expand():
        return None
    tried: set[int] = set()
    while waiting := [i for i in route if i not in {r[0] for r in reactions} and i not in tried]:
        i = min(waiting, key=lambda i: (not any(form(t) in pure for t in sides[i][0]),
                                        i != route[-1], sorted(repr(form(t)) for t in sides[i][0])))
        tried.add(i)
        for before in (True, False):
            if not any(r[0] == i for r in reactions):
                forms.update(form(unmade(t, i) if before else t) for t in sides[i][0])
                if not expand():
                    return None
    return reactions, agents


def _ways_through(over: tuple[Statement, ...], route: list[int], drop: frozenset = frozenset(),
                  seeded: bool = False) -> tuple[list[tuple], list[list[int]], set, dict] | None:
    """The elementary ways through the reactions of the ``route`` rows (:func:`_expanded`), the
    reactions of ``drop`` left out, each the least set of reactions, with how often each turns,
    making as much of every form some reaction takes as they use up, but what the last row makes,
    and, on a way through the last row, a form in a state only rows leaving that state unwritten
    take, and, ``seeded``, one the model may start with (:func:`_as_model_starts`) but what a
    reaction joining molecules makes (ES of `E + S -> ES`), a pool they may take from and add to,
    by double description; the reactions; the forms balanced so; and each form's molecule.
    ``None`` past :data:`_MOST_FORMS` or :data:`_MOST_WAYS`."""
    if (got := _expanded(over, route)) is None:
        return None
    reactions, agents = got
    starts, sides = _start_locations(over), {i: _bound_both(over[i]) for i in route}
    ordered = sorted((r for r in reactions if r not in drop), key=repr)
    # What the last row makes is the reaction's to make, or a step's to take (A of `B -> A`
    # after `A + A -> B`), not to balance: a step taking it after is beside the reaction.
    mine = {x for r in ordered if r[0] == route[-1] for x in r[2]}
    # What it makes bound holds its partners too (EGF of `EGFR{!EGF} -> EGFR{!EGF, pY1068}`).
    mine |= {y for r in ordered for y in r[2] if any(_bonded(x, y) for x in mine)}
    # What a degradation lets go is no product but goes round, where a step takes it (the other R
    # of `R binds R` before `R{!R} is degraded`), drawn on as the model starts it.
    freed = mine if isinstance(over[route[-1]], DecreaseAmount) else set()
    mine = mine - freed
    balanced = sorted({x for r in ordered for x in r[2]} & {x for r in ordered for x in r[1]}
                      - mine, key=repr)
    # A form only rows leaving its turned states unwritten take (S{pS1} of `E + S -> ES` beside
    # `ES -> E + S{pS1}`) may also be left made (an export, after the reactions): those rows take
    # it back, not on.
    def unspelt(x: tuple) -> bool:
        turned = {k for k, v in x[1] if (v != starts.get(x[0]) if k == ("location",)
                                         else k[0] != "mut" and v)}
        return bool(turned) and all(not turned & set(_states(t)) for r in ordered if x in r[1]
                                    for t in sides[r[0]][0] if t.name == x[0])

    out = [m for m, x in enumerate(balanced) if x not in freed and unspelt(x)]
    seeds = [m for m, x in enumerate(balanced) if seeded and _as_model_starts(agents[x], starts)
             and not any(x in r[2] and _complexes(r[1]) > _complexes(r[2]) for r in ordered)]
    drawn_on = sorted({*seeds, *(m for m, x in enumerate(balanced)
                                 if x in freed and _as_model_starts(agents[x], starts))})
    pools = [*((-1, m) for m in sorted({*out, *seeds})), *((1, m) for m in drawn_on)]
    n_all = len(ordered) + len(pools)
    rows = [([r[2].count(x) - r[1].count(x) for x in balanced],
             [int(k == n) for k in range(n_all)]) for n, r in enumerate(ordered)] + [
        ([sign * int(j == m) for j in range(len(balanced))],
         [int(k == len(ordered) + e) for k in range(n_all)])
        for e, (sign, m) in enumerate(pools)]

    def support(w: tuple) -> int:
        return sum(1 << k for k, x in enumerate(w[1]) if x)

    todo = set(range(len(balanced)))
    while todo:  # the form pairing fewest rows first, keeping the rows between few
        m = min(todo, key=lambda m: (sum(w[0][m] > 0 for w in rows)
                                     * sum(w[0][m] < 0 for w in rows), m))
        todo.discard(m)
        up, down = [w for w in rows if w[0][m] > 0], [w for w in rows if w[0][m] < 0]
        held = [(support(o), id(o)) for o in rows]
        new, kept = [], sum(w[0][m] == 0 for w in rows)
        for p in up:
            for q in down:
                both = support(p) | support(q)
                if any(o & ~both == 0 for o, k in held if k != id(p) and k != id(q)):
                    continue
                a, b = -q[0][m], p[0][m]
                w = ([a * x + b * y for x, y in zip(p[0], q[0])],
                     [a * x + b * y for x, y in zip(p[1], q[1])])
                g = math.gcd(*w[0], *w[1])
                new.append(([x // g for x in w[0]], [x // g for x in w[1]]))
                if kept + len(new) > _MOST_WAYS:
                    return None
        rows = [w for w in rows if w[0][m] == 0] + new
    last = {k for k, r in enumerate(ordered) if r[0] == route[-1]}
    ways = [(w[1][:len(ordered)], any(w[1][len(ordered):]),
             {x: v for n, (sign, m) in zip(w[1][len(ordered):], pools) if n
              for x, v in [(balanced[m], sign)]}) for w in rows if any(w[1][:len(ordered)])]

    # What the model starts with is drawn on where no way makes it, from no product of the last
    # row, but from what it is made back into (M, not X, of `M + M -> D`, `D -> M + X`, `X -> P`).
    into = [({x for x, v in pool.items() if v > 0}, {x for x, v in pool.items() if v < 0})
            for _, _, pool in ways]
    makes = [(on, off) for (w, _, _), (on, off) in zip(ways, into)
             if not any(n and mine & {*r[1]} for n, r in zip(w, ordered))]
    supplied: set[tuple] = set()
    while grew := {x for on, off in makes for x in off - supplied if all(
            y in supplied or not any(x in q and y in o for q, o in makes) for y in on)} - supplied:
        supplied |= grew

    drawn = [on for (w, _, _), (on, _) in zip(ways, into) if _runs(w, ordered, route[-1])]
    none, some = any(not on for on in drawn), any(not on & supplied for on in drawn)
    return ordered, [w for (w, pooled, _), (on, _) in zip(ways, into) if not pooled or any(
        w[k] for k in last) and not (none and on or some and on & supplied)], set(balanced), agents


def _change(way: list[int], reactions: list[tuple]) -> dict[tuple, int]:
    """What a turn of ``way`` makes of each form, less what it uses up; none it leaves alone."""
    net: Counter = Counter()
    for n, r in ((n, r) for n, r in zip(way, reactions) if n):
        net.update({x: n * r[2].count(x) for x in r[2]})
        net.subtract({x: n * r[1].count(x) for x in r[1]})
    return {x: v for x, v in net.items() if v}


def _loops(way: list[int], reactions: list[tuple]) -> bool:
    """Whether ``way`` changes nothing, going round: not from a source of what it uses up."""
    return not _change(way, reactions) and all(r[1] for n, r in zip(way, reactions) if n)


def _runs(way: list[int], reactions: list[tuple], end: int) -> bool:
    """Whether ``way`` goes on through row ``end``, making some of what that row makes."""
    net = _change(way, reactions)
    ends = {x for r in reactions if r[0] == end for x in r[2]}
    return any(n and r[0] == end for n, r in zip(way, reactions)) and (
        any(net.get(x, 0) > 0 for x in ends) if ends else bool(net))


def _as_started(agent: Agent, keys: set[tuple], starts: dict[str, str]) -> Agent:
    """``agent``, in each state of ``keys`` it writes none of, as the model starts it: unmodified,
    inactive, free, where it starts (:func:`_start_locations`)."""
    for k in sorted(keys - set(_states(agent)), key=repr):
        if k[0] == "mod":
            agent.mods.append(ModCondition(*k[1:], False))
        elif k[0] == "activity":
            agent.activity = ActivityCondition(k[1], False)
        elif k[0] == "location":
            agent.location = starts.get(agent.name)
        elif k[0] == "bond":
            agent.bound_conditions.append(BoundCondition(Agent(k[1]), False))
    return agent


def _bonded(x: tuple, y: tuple) -> bool:
    """Whether the forms ``x`` and ``y`` (:func:`_expanded`) are bound to each other."""
    return x[0] != y[0] and bool(dict(y[1]).get(("bond", _n(x[0])))
                                 and dict(x[1]).get(("bond", _n(y[0]))))


def _complexes(side: tuple) -> int:
    """How many molecules or complexes the forms of ``side`` are."""
    return sum(not any(_bonded(x, y) for y in side[:n]) for n, x in enumerate(side))


def _as_model_starts(a: Agent, starts: dict[str, str]) -> bool:
    """``a`` as the model starts it: unmodified, inactive, free, where it starts."""
    return all(v == starts.get(a.name, v) if k == ("location",) else k[0] == "mut" or not v
               for k, v in _states(a).items())


_known_roles: dict[tuple, tuple] = {}


def _roles(over: tuple[Statement, ...]) -> tuple[dict[int, set[int]], set[int]]:
    """:func:`_found_roles`, found once per chain."""
    if (key := rows_key(over)) not in _known_roles:
        if len(_known_roles) > 256:
            _known_roles.clear()
        _known_roles[key] = _found_roles(over)
    back, driving = _known_roles[key]
    return {i: set(k) for i, k in back.items()}, set(driving)


def _found_roles(over: tuple[Statement, ...]) -> tuple[dict[int, set[int]], set[int]]:
    """The rows of a chain ``over`` turning another back, and those but the last driving another
    row on (:func:`_links`: RAF's phosphorylation of MEK before MEK's of ERK; `D binds RAF` before
    `RAF{~D}` acts), read as driving it (control rows left off what they turn, :func:`_as_read`).
    Turning back: on the way through the last row's reaction (:func:`_partition`), a row of a
    loop changing nothing (:func:`_ways_through`) on no way through it changing something, from
    any form the model may start with, turns back the loop's other rows (a phosphatase beside its
    kinase, in one row or two; `C -> A` beside `A -> B`, `B -> C` before `C -> P`), the last row
    too where it is on the loop, or, where every row of the loop is off them, each other (`ES + S
    -> ESS`, `ESS -> ES + S` beside `E + S -> ES`, `ES -> E + P`). Beside it, a row taking only
    what one of another's makes, into what that one takes, nothing it makes taken or read by a
    third row (PTEN's `PIP3 -> PIP2` beside PI3K's `PIP2 -> PIP3 + H` before `PIP3 activates
    PDK1`), as both are written (not NF1's `NF1 binds RAS{gtpbound:on}` beside `NF1{!RAS} ->
    NF1{~RAS} + RAS{gtpbound:off, ~NF1}`, though `SOS is a GEF for RAS` turns `gtpbound`). Of
    either, never the row joining molecules, which the rest take apart (`S + X -> SX` beside `SX ->
    S + X`), nor one making what the last row makes of what is not made back of it, a source."""
    from .constraints import _subject

    end = len(over) - 1
    controls = frozenset(i for i in range(end) if isinstance(over[i], _CONTROL))
    read = tuple(s if i in controls else _as_read(s, [over[j] for j in sorted(controls)])
                 for i, s in enumerate(over))
    on = _partition(read, controls)
    route = [*(i for i in range(end) if i not in controls), end]
    driving = {i for i in route[:-1] if any(
        _links(read[i], read[j]) for j in range(end + 1) if j != i)}
    out: dict[int, set[int]] = {}

    def joins(ring: set[int], reactions: list) -> set[int]:  # the rest take apart again
        return {r[0] for r in reactions if r[0] in ring and _complexes(r[1]) > _complexes(r[2]) > 0}

    if (found := _ways_through(read, [*sorted(on - {end}), end], seeded=True)) is not None:
        reactions, ways = found[:2]

        def turned(w: list[int]) -> set[int]:
            return {r[0] for n, r in zip(w, reactions) if n}

        def leads(forms: set) -> set:  # to what is made of ``forms``, on through any row
            while grew := {x for r in reactions if forms & {*r[1]} for x in r[2]} - forms:
                forms = forms | grew
            return forms

        # Each way through making some of what the last row makes, but a detour, making what one
        # with fewer of its rows makes.
        mine = {x for r in reactions if r[0] == end for x in r[2]}
        nets = [(turned(w), _change(w, reactions)) for w in ways if _runs(w, reactions, end)]
        through = set().union(*(r for r, n in nets if not any(q < r and m == n for q, m in nets)))
        written = None
        # A row making what the last row makes of what is not made back is a source of it (b of
        # `b: S + ATP -> S{pS1} + ADP`, `r: ADP -> ATP` beside `K phosphorylates S at S1`).
        sources = {r[0] for r in reactions if mine & {*r[2]} - {*r[1]}
                   and not {*r[1]} <= leads({*r[2]})}
        for ring in (turned(w) for w in ways if _loops(w, reactions)):
            off = ring - through - {end}
            if off == ring and (written := written or _ways_through(
                    over, [*sorted(on - {end}), end], seeded=True)) and not any(
                    ring == {x[0] for n, x in zip(v, written[0]) if n}
                    and not _change(v, written[0]) for v in written[1]):
                continue  # a ring as both are written (not NF1's `N + R{gtpbound:on} -> NR`,
                # `NR -> N + R{gtpbound:off}` though `G is a GEF for R` turns `gtpbound`)
            if off == ring:  # but a row feeding one off both (b of `b+v` with `ES2 -> E + P2`)
                off = ring - {r[0] for r in reactions if r[0] in ring and any(
                    x in q[1] for x in r[2] for q in reactions
                    if q[0] not in ring | through | {end})} or ring
            if off == ring:
                off = ring - joins(ring, reactions)
            off = off - sources
            for i in off:
                out.setdefault(i, set()).update(ring - off or ring - {i})
    if (got := _expanded(over, route)) is None:
        return out, driving
    reactions, agents = got
    each = {i: [(r[1], r[2]) for r in reactions if r[0] == i] for i in route}

    def reads(j: int, x: tuple) -> bool:
        return (c := _subject(over[j])) is not None and _one(agents[x], c)

    def used(j: int, x: tuple) -> bool:
        return any(x in t for t, _ in each.get(j, ())) or reads(j, x)

    for i, k in ((i, k) for i in sorted(set(route) - on) for k in route if k != i and each[i]):
        joined = joins({i, k}, reactions)
        if i not in joined and all(
                t and any(m == t2 and not Counter(t) - Counter(m2)
                          and not (Counter(m2) - Counter(t)).keys() & set(t) for t2, m2 in each[k])
                for t, m in each[i]) and (k in joined or not any(
                    used(j, x) for j in range(end + 1) if j not in (i, k)
                    for _, m in each[i] for x in m)):
            out.setdefault(i, set()).add(k)
    return out, driving


def _one_reaction(over: tuple[Statement, ...], rows: list[str], route: list[int]
                  ) -> tuple[Composed, set[str], set[int]]:
    """The one reaction the ``route`` rows (the last row last) are (:func:`_ways_through`), the
    molecules going round it, and the rows on its ways through: what
    every way through the last row makes and uses up, of whole molecules, per turn of it, scaled
    to whole ones (ALDO's `F16BP -> DHAP + G3P` and TPI's `DHAP -> G3P` before GAPDH's `G3P + NAD
    -> BPG + NADH` are `F16BP + 2 NAD -> 2 BPG + 2 NADH`), what goes round left out (E of `E + S
    -> ES`, `ES -> E + P`), each molecule in the states the rows write it in. A row on no way
    through drives it: a source, a drain, a loop (`A -> B + X by E`, `B -> C by F`, `C -> A by G`
    before `A -> P by K`). Refused: rows making the reaction two ways, those on none making some of
    what it makes from something else too (`J -> P` beside `S -> P by K`), and a row taking back,
    its state unwritten, what a loop makes (`S + ATP -> S{pS1} + ADP` on S{pS1})."""
    end, key = route[-1], JOIN.join(rows)

    def drains(way: list[int], reactions: list[tuple]) -> bool:
        """Whether ``way`` ends in a row degrading what the last row makes (`D decreases X{!K}`
        beside `X binds K` and `X{!K} autophosphorylates at Y1`)."""
        return not _runs(way, reactions, end) and any(n and r[0] != end and isinstance(
            over[r[0]], DecreaseAmount) for n, r in zip(way, reactions))

    found = _ways_through(over, route)
    if drawn := found is not None and not any(
            (_change(w, found[0]) or _loops(w, found[0])) and not drains(w, found[0]) and any(
                n and r[0] == end for n, r in zip(w, found[0])) for w in found[1]):
        found = _ways_through(over, route, seeded=True)
    if found is None:
        raise MechanismError(
            f"binding {key!r}: its rows make more forms, or ways through them, than a binding "
            "follows: bind some apart")
    reactions, ways, balanced, agents = found
    starts = _start_locations(over)
    written: dict[tuple, set] = {}
    for a in (a for i in route for t, m in [_bound_both(over[i])]
              for a in [*t, *(x for x, _ in m)]):
        for k, v in _states(a).items():
            written.setdefault((a.name, k), set()).add(v)
        for b in (b for b in a.bound_conditions if b.is_bound):  # a bond is its partner's too
            written.setdefault((b.agent.name, ("bond", _n(a.name))), set()).add(True)
    # A form as the binding tells it apart: by the states its rows turn or write two ways, or one
    # reaction takes or makes it in two (S{pS5} is S beside `S -> P`, not beside `S{-pS5} -> P`
    # nor in `S{pS5} + S -> D`), as the last row writes it where they do not.
    def apart(x: tuple, y: tuple) -> set:
        return {(x[0], k) for k in {*dict(x[1]), *dict(y[1])}
                if dict(x[1]).get(k) != dict(y[1]).get(k)} if x[0] == y[0] else set()

    told = {k for r in reactions for x in r[1] for q in reactions for y in q[2]
            for k in apart(x, y)} | {k for k, vs in written.items() if len(vs) > 1} | {
        k for r in reactions for q in reactions if r[0] != q[0] for x in r[2] for y in q[2]
        for k in apart(x, y)} | {
        k for r in reactions for side in r[1:] for x in side for y in side for k in apart(x, y)}
    rep: dict[tuple, tuple] = {}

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

    def plain(x: tuple) -> tuple:
        return rep.setdefault((x[0], tuple((k, v) for k, v in x[1] if (x[0], k) in told)), x)

    for r in (r for r in reactions if r[0] == end):
        for x in sorted({*r[1], *r[2]}, key=repr):
            plain(x)

    def net(way: list[int]) -> dict[tuple, Fraction]:
        out: dict[tuple, int] = {}
        for n, r in ((n, r) for n, r in zip(way, reactions) if n):
            for x in dict.fromkeys((*r[1], *r[2])):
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

    through = [w for w in ways if turns(w, end) and not drains(w, reactions)]
    nets = [net(w) for w in through]
    if drawn:  # from what the rows turn into each other, by the fewest (`A -> P` of a loop's A)
        by_, gives = ([{i for i in route if turns(w, i)} for w in through],
                      [{x: v for x, v in n.items() if v > 0} for n in nets])
        least = [k for k, _ in enumerate(through) if not any(
            q < by_[k] and g == gives[k] for q, g in zip(by_, gives))]
        through, nets = [through[k] for k in least], [nets[k] for k in least]
    # A way through making none of what the last row makes, a row taking that back in a state it
    # leaves unwritten (`E + S -> ES` the S{pS1} of `ES -> E + S{pS1}`), goes round.
    for w in (w for w in through if not _runs(w, reactions, end)
              and not isinstance(over[end], DecreaseAmount)):
        for r, x in ((r, x) for k, r in enumerate(reactions) if w[k] for x in r[1] if any(
                q[0] == end and x in q[2] for q in reactions)):
            if other := next((y for q in reactions if q[0] == r[0] for y in q[1] if any(
                    k not in _states(t) for _, k in apart(x, y)
                    for t in _bound_both(over[r[0]])[0] if t.name == x[0])), None):
                raise MechanismError(
                    f"binding {key!r}: row {rows[r[0]]!r} takes back the `{shown(x)}` row "
                    f"{rows[end]!r} makes, so rows {by(w)} go round, making none of it. Write the "
                    f"state it takes {x[0]} in (`{shown(other)}`), or bind the rows apart")
    # Else a way through changing nothing goes round a loop.
    through, nets = [w for w in through if net(w)], [n for n in nets if n]
    # A way through making what one with fewer of its rows makes is a detour (K's phosphorylation
    # of S{pS2} between J's and its degradation, which takes S{pS2} either way): no step of it.
    used = [{i for i in route if turns(w, i)} for w in through]
    detours = {k for k in range(len(through)) if any(
        used[j] < used[k] and nets[j] == nets[k] for j in range(len(through)))}
    made = {x for n in nets for x, v in n.items() if v > 0}
    names = {x[0] for n in nets for x in n}

    def round_(ways: list) -> set[tuple]:
        """The forms the reactions of ``ways`` lead back to themselves."""
        after: dict[tuple, set] = {}
        for r in (r for k, r in enumerate(reactions) if any(w[k] for w in ways)):
            for x in r[1]:
                after.setdefault(x, set()).update(r[2])
        led = {x: set(ys) for x, ys in after.items()}
        for mid in after:
            for ys in led.values():
                if mid in ys:
                    ys |= led[mid]
        return {x for x, ys in led.items() if x in ys}

    # A loop beside the ways through drives them, the reaction the rest's (LDH's `PYR + NADH -> LAC
    # + NAD` beside GAPDH's `G3P + NAD -> BPG + NADH` before MDH1's `OAA + NADH -> MAL + NAD`).
    loops = [w for w in ways if w not in through and round_([w])]
    # One whose net is the reaction's own is another way through it (IDH2's `ICT + NADP -> AKG +
    # NADPH` and NNT's `NADPH + NAD -> NADP + NADH` beside IDH3's `ICT + NAD -> AKG + NADH`).
    through += [w for w in loops if net(w) in nets]
    loops = [w for w in loops if w not in through]

    def unlike(x: tuple, q: tuple) -> bool:  # in another state than ``q`` turns the molecule from
        return any(dict(x[1]).get(at) != value and any(
            dict(z[1]).get(at) != value for z in q[2] if z[0] == x[0])
            for y in q[1] if y[0] == x[0] for at, value in y[1])

    for loop in filter(net, loops):
        given = {x for k, r in enumerate(reactions) if loop[k] for x in r[2]}
        if again := next(((r[0], x, y) for k, r in enumerate(reactions) if loop[k]
                          for x in r[1] if x in given for q in reactions
                          if q[0] == r[0] and unlike(x, q) for y in q[1] if y[0] == x[0]),
                         None):
            # The other form it takes, unless the reaction makes it (then the loop's own).
            mine = any(n.get(plain(again[2]), 0) > 0 for n in nets)
            many = sum(bool(turns(loop, i)) for i in route) > 1
            raise MechanismError(
                f"binding {key!r}: {'rows' if many else 'row'} {by(loop)} "
                f"{'go' if many else 'goes'} round, row {rows[again[0]]!r} taking back the "
                f"`{shown(again[1])}` {'they make' if many else 'it makes'}. Write the state it "
                f"takes {again[1][0]} in (`{shown(again[1 if mine else 2])}`), or bind the rows "
                "apart")
    steps = {i for k, w in enumerate(through) if k not in detours for i in route if turns(w, i)}

    def another(w: list[int]) -> bool:
        """Its rows but the steps make some of what the reaction makes, using something up: not a
        source (`J increases P`), nor changing the reaction's molecules as a way does (HK1's `GLC +
        ATP -> G6P + ADP` beside HK2's `GLC -> G6P`), nor sharing a part of its change beside one
        of its own (LYN's ATP -> ADP on FCER1G, before SYK's on LAT)."""
        all_ = net(w)
        adds = net([n * (r[0] not in steps) for n, r in zip(w, reactions)])

        def both(change: dict) -> bool:  # uses something up and makes something
            return any(v < 0 for v in change.values()) and any(v > 0 for v in change.values())

        def split(change: dict) -> tuple[dict, dict]:  # of the reaction's molecules, and others
            return ({x: v for x, v in change.items() if x[0] in names},
                    {x: v for x, v in change.items() if x[0] not in names})

        def scaled(own: dict, n: dict) -> bool:
            return own.keys() <= n.keys() and len({v / n[x] for x, v in own.items()}) == 1

        whole, (part, other) = split(all_)[0], split(adds)
        alike = any(whole.keys() == n.keys() and scaled(whole, n) and (
            any(v < 0 for v in whole.values()) or all(v > 0 for v in all_.values()))
            or both(other) and both(part) and scaled(part, n) and all(
                v * n[x] > 0 for x, v in part.items())
            and both({x: v for x, v in n.items() if x not in part}) for n in nets)
        return not alike and any(v < 0 for v in adds.values()) and any(
            v > 0 and x in made for x, v in adds.items())

    each = [[int(j == k) for j in range(len(reactions))] for k, r in enumerate(reactions)
            if not any(turns(w, r[0]) for w in ways)]
    if extra := [w for w in [*ways, *each] if w not in through and another(w)]:
        through, nets = [*through, *extra], [*nets, *map(net, extra)]
    elif steps | {end} != set(route):  # what the reaction does not need drives it
        return _one_reaction(over, rows, [i for i in route if i in steps | {end}])
    if not nets:
        raise MechanismError(
            f"binding {key!r}: row {rows[end]!r} turns none of the forms its rows give it, each "
            "already as it makes it (where it starts) or in a state it does not take: write the "
            "state or location it takes them in, or bind the rows apart")
    if len(distinct := [n for k, n in enumerate(nets) if n not in nets[:k]]) > 1:
        a, b = (next(w for w in through if net(w) == n) for n in distinct[:2])
        # One set of rows taking a molecule in states they leave unwritten (ERK of `ERK + ATP ->
        # ERK{pT185} + ADP`).
        was = next((x for m, o in (distinct[:2], distinct[1::-1]) for x, v in m.items()
                    if v < 0 and x not in o), None) if by(a) == by(b) else None

        def sides(w: list[int], side: int) -> list[tuple]:
            return [(r[0], x) for k, r in enumerate(reactions) if w[k] for x in r[side]]

        def contradicts(i: int, x: tuple) -> bool:
            """Whether row ``i`` writes the molecule of ``x`` in another state."""
            return any(t.name == agents[x].name and _states(agents[x]).get(k, v) != v
                       for t in named_agents(over[i]) for k, v in _states(t).items())

        # Else a row taking in one way the form another makes it, in the other as it starts
        # (`C -> D{pS2}` before `K phosphorylates D at S1`); or one row making a molecule in
        # one form, another taking it in another (ASP made where it starts, taken from the
        # mitochondria).
        fed = next(((j, x) for p, q in ((a, b), (b, a)) for j, x in sides(p, 1)
                    if any(i != j and y == x for i, y in sides(p, 2)) and any(
                        k == j and y[0] == x[0] and y != x for k, y in sides(q, 1))), None)
        apart_ = next(((i, x, j, y) for p, q in ((a, b), (b, a)) for i, x in sides(p, 2)
                       for j, y in sides(q, 1) if i != j and x[0] == y[0] and x != y
                       and (j, x) not in sides(p, 1) and not contradicts(i, y)), None)
        raise MechanismError(
            f"binding {key!r}: its rows make the reaction of row {rows[end]!r} two ways, "
            f"`{said(distinct[0])}` by rows {by(a)} and `{said(distinct[1])}` by rows {by(b)}: "
            "one rate is not both. " + (
                f"Write the state they take {was[0]} in (`{shown(was)}`), or bind" if was else
                f"Write the state row {rows[fed[0]]!r} takes {fed[1][0]} in (`{shown(fed[1])}`), "
                "or bind" if fed else
                f"Row {rows[apart_[0]]!r} makes `{shown(apart_[1])}`, which row "
                f"{rows[apart_[2]]!r} takes as `{shown(apart_[3])}`: write one form for both, or "
                "bind" if apart_ else "Bind" if extra else "Write them alike, or bind")
            + " the rows apart")
    scale = math.lcm(*(v.denominator for v in distinct[0].values()))

    every = {x for r in reactions for x in {*r[1], *r[2]}}

    def stated(x: tuple) -> Agent:
        """The molecule of form ``x`` in the states the rows write it in, but one the forms it
        stands for differ in (S of `S -> P by K` beside `S{pS5} -> P by J`)."""
        a = agents[x]
        keep = {k for n, k in written if n == x[0]} - {
            k for y in every if plain(y) == x for _, k in apart(x, y)}
        out = _with_facets(Agent(a.name), a, {k for k in _facets(a) if k in keep})
        out.bound_conditions = [deepcopy(b) for b in a.bound_conditions
                                if ("bond", _n(b.agent.name)) in keep]
        return out

    whole = {x: int(v * scale) for x, v in distinct[0].items()}

    def unpaired(sign: int) -> Counter:
        """Per molecule and partner, the bonds on one side no molecule there answers."""
        n = Counter((x[0], b.agent.name) for x, v in whole.items() if v * sign > 0
                    for b in stated(x).bound_conditions if b.is_bound for _ in range(abs(v)))
        return Counter({(a, b): n[a, b] % 2 if a == b else n[a, b] - n[b, a] for a, b in n})

    # A bond answered by no molecule binds a partner outside the reaction, the same on both sides,
    # or one the reaction takes into it (B of `A + B -> A{!B}`) or lets go.
    took, gave = unpaired(-1), unpaired(1)
    net = Counter()
    for x, v in whole.items():
        net[x[0]] += v
    # (Only a plain one: the rule writes it as a bare partner.)
    bare = {x[0] for x, v in whole.items() if v < 0 and not _states(stated(x))}
    if half := next(((a, b) for a, b in [*took, *gave] if (d := gave[a, b] - took[a, b]) and (
            -net[b] < d or b not in bare if d > 0 else net[b] < -d)), None):
        raise MechanismError(
            f"binding {key!r}: its rows compose into `{said(distinct[0])}`, which binds "
            f"{half[0]} to {half[1]} with no {half[1]} to bind: one member of a complex turned, "
            "its partner left out. Bind the binding step apart, or name the `reaction` reading "
            "it as driving")
    # What goes round: E and ES of `E + S -> ES`, `ES -> E + P`.
    kept = {x[0] for x in round_(through)}
    takes = _joined([stated(x) for x, v in sorted(whole.items(), key=repr) for _ in range(-v)])
    makes = _joined([stated(x) for x, v in sorted(whole.items(), key=repr) for _ in range(v)])
    # A removal makes nothing: what it takes away, as `statements._REACTIONS` writes one.
    return Composed(takes, [(a, 1) for a in makes] or [(a, -1) for a in takes]), kept - {
        x[0] for x in whole}, {i for k, w in enumerate(through) if k not in detours
                               for i in route if turns(w, i)}


def _joined(side: list[Agent]) -> list[Agent]:
    """``side``, each molecule bound to its partners (:func:`_bound_both`), with each complex
    written once: from the molecule of it in the most states, each other as the partner of the
    first it is found bound to."""
    left, out = sorted((deepcopy(a) for a in side), key=lambda a: -len(_facets(a))), []
    while left:
        out.append(host := left.pop(0))
        todo, placed, back = [host], [host], {}
        while todo:
            a = todo.pop(0)
            for b in a.bound_conditions:
                if b is back.get(id(a)):
                    continue
                m = next((x for x in left if b.is_bound and x.name == b.agent.name and any(
                    c.is_bound and c.agent.name == a.name for c in x.bound_conditions)), None)
                if m is not None:
                    left.remove(m)
                    b.agent = m
                    back[id(m)] = next(c for c in m.bound_conditions
                                       if c.is_bound and c.agent.name == a.name)
                    placed.append(m)
                    todo.append(m)
        names = {x.name for x in placed}
        for x in placed[1:]:
            x.bound_conditions = [c for c in x.bound_conditions if not (
                c.is_bound and c.agent.name in names and not any(c.agent is y for y in placed))]
    return out


def _molecules(side: list[Agent]) -> list[Agent]:
    """Each molecule of ``side``, bound to the partners it is written bound to, by name."""
    out = []

    def visit(a: Agent, partner: str | None) -> None:
        x = deepcopy(a)
        x.bound_conditions = [BoundCondition(Agent(b.agent.name), b.is_bound)
                              for b in a.bound_conditions] + (
            [BoundCondition(Agent(partner))] if partner else [])
        out.append(x)
        for b in a.bound_conditions:
            if b.is_bound:
                visit(b.agent, a.name)
    for a in side:
        visit(a, None)
    return out


def _plainly(agent: Agent, starts: dict[str, str]) -> Agent:
    """``agent`` in the states it is in but its start: modified, active, bound, moved."""
    a = deepcopy(agent)
    a.mods = [m for m in a.mods if m.is_modified]
    a.activity = a.activity if a.activity is not None and a.activity.is_active else None
    a.bound_conditions = [b for b in a.bound_conditions if b.is_bound]
    a.location = None if a.location == starts.get(a.name) else a.location
    return a


def _said_reaction(reaction: Composed, starts: dict[str, str]) -> str:
    def side(xs: list[Agent]) -> str:
        return " + ".join(_agent_said(_plainly(x, starts)) for x in xs) or "nothing"
    return f"{side(reaction.takes)} -> {side([x for x, e in reaction.makes if e > 0])}"


def _is_reading(given: Statement, reading: Composed, starts: dict[str, str]) -> bool:
    """Whether reaction ``given`` (a conversion, by no catalyst) is ``reading``: one molecule for
    each, of its name, in every state it is in but its start (:func:`_plainly`), none written
    otherwise."""
    from .statements import taken_and_made

    def bound(a: Agent) -> list[str]:
        return sorted(b.agent.name for b in a.bound_conditions if b.is_bound)

    def fits(g: Agent, r: Agent) -> bool:
        return (g.name == r.name and bound(g) == bound(r) and _compatible(g, r, set()) and
                _facets(_plainly(r, starts)).items() <= _facets(g).items() <= _facets(r).items())

    def match(gs: list[Agent], rs: list[Agent]) -> bool:
        if not gs:
            return not rs
        return any(fits(gs[0], r) and match(gs[1:], rs[:k] + rs[k + 1:])
                   for k, r in enumerate(rs))

    takes, makes = taken_and_made(given)
    return given.subj is None and match(_molecules(takes), _molecules(reading.takes)) and match(
        _molecules([x for x, e in makes if e > 0]),
        _molecules([x for x, e in reading.makes if e > 0]))


def _reading(over: tuple[Statement, ...], rows: list[str], aside: set[int],
             apart: frozenset[int] = frozenset()) -> tuple[list[int], Composed, set[str]]:
    """The reaction the rows ``over`` are, read with the control rows (:data:`_CONTROL`) and the
    bindings ``apart`` driving it, what they turn or bind left off what they feed
    (:func:`_as_read`), the ways back ``aside`` (:func:`_roles`) left off: the rows on its way
    through, the last last; the reaction; what goes round it. A row beside the ways through (`J
    increases P`) drives the reaction."""

    end = len(over) - 1
    if apart := apart | {i for i in range(end) if isinstance(over[i], _CONTROL)}:
        bound = tuple(over[i] for i in sorted(apart))
        over = tuple(s if i in apart else _as_read(s, bound) for i, s in enumerate(over))
    on = _partition(over, apart)
    if (many := next((i for i in sorted(on - {end})
                      if isinstance(over[i], Complex) and len(over[i].members) > 2), None)
            ) is not None:
        n = len(over[many].members)
        raise MechanismError(
            f"binding {JOIN.join(rows)!r}: row {rows[many]!r} binds {n} molecules, which INDRA "
            f"builds as {n * (n - 1) // 2} bindings of two, no one step of a reaction: write "
            "the binding of two the rows need, or bind it apart")
    kinds: dict[str, dict[str, int]] = {}
    for i in range(len(over)):
        for a in (a for side in _bound_both(over[i]) for x in side
                  for a in [x[0] if isinstance(x, tuple) else x]):
            for k in (k for k in _states(a) if k[0] == "activity"):
                kinds.setdefault(a.name, {}).setdefault(k[1], i)
    if two := next(((n, k) for n, k in kinds.items() if len(k) > 1), None):
        (t, i), (u, j) = sorted(two[1].items(), key=lambda x: x[1])[:2]
        raise MechanismError(
            f"binding {JOIN.join(rows)!r}: rows {rows[i]!r} and {rows[j]!r} write {two[0]}'s "
            f"`{t}` and `{u}` activities, which one form of it cannot hold both of: write one "
            "activity for both, or bind the rows apart")
    route = [*sorted(on - aside - {end}), end]
    composed, kept, through = _one_reaction(over, rows, route)
    return [*sorted(through - {end}), end], composed, kept


def _readings(over: tuple[Statement, ...], rows: list[str], aside: set[int]
              ) -> list[tuple[frozenset[int], list[int], Composed, set[str]]]:
    """Each reaction a joint binding's rows admit (:func:`_reading`): the whole, every row on its
    way through a step; and with each set of its binding steps read as driving it instead, their
    partners inputs, where the rest still are one reaction, letting go of no such partner (the L of
    `L binds R` before `R{!L} + S -> R{~L} + L + P`, made of nothing)."""
    end = len(over) - 1
    bindings = [i for i in sorted(_partition(over) - {end}) if isinstance(over[i], Complex)]
    out = []
    for apart in (frozenset(c) for n in range(len(bindings) + 1)
                  for c in combinations(bindings, n)):
        try:
            got = (apart, *_reading(over, rows, aside, apart))
        except MechanismError:
            continue
        new = {a.name for a, e in got[2].makes if e > 0} - {
            a.name for a in _molecules(got[2].takes)}
        if new & {m.name for i in apart for m in over[i].members}:
            continue
        if all(r[2].to_json() != got[2].to_json() for r in out):
            out.append(got)
    return out


def _folded_forms(over: tuple[Statement, ...], out: tuple[Statement, ...], rows: list[str],
                  driving: set[int], steps: set[int], aside: set[int],
                  composed: Composed | None, kept: set[str]) -> list[dict]:
    """The forms folding the rows ``over`` takes out of the model (:attr:`Emission.folded_forms`):
    what a row before the last makes, as the chain reads it (``out``), that no rule makes any more:
    the form a step turns, or one it makes new, by name where the reaction (``composed``, else the
    last row's) has no form of it and it does not go round (``kept``); what a row driving it
    makes and uses up, a catalyst it changes (MEK of RAF -> MEK -> ERK) or, driving no row on
    (``driving``, :func:`_roles`), beside it. A way back (``aside``; PTEN's `PIP3 -> PIP2` beside
    PI3K's) folds nothing away."""
    from .statements import taken_and_made

    end, starts = len(over) - 1, _start_locations(over)
    gives = given_back(over)
    takes, makes = taken_and_made(composed or out[end])
    reaction = [*takes, *(x for x, _ in makes)]
    left = {n for a in reaction for n in (a.name, *(
        b.agent.name for b in a.bound_conditions if b.is_bound))} | kept  # S of `Q{!S}`
    taking = [t for k in (*sorted(steps), end) for t in _bound_both(out[k])[0]]

    def started(a: Agent) -> Agent:
        """``a`` in the states a row taking it writes, as it starts where it writes none (ERK{pT185,
        -pY187} between its phosphorylations, B{-pS1} of `A -> B` before B's)."""
        return _as_started(a, {k for t in taking if _one(a, t) for k in _states(t)}, starts)

    forms: list[dict] = []
    for i in range(end):
        if isinstance(over[i], _CONTROL) or i in aside:
            continue
        taken, given = _bound_both(out[i])
        made = [a for a, e in given if e > 0]
        if i not in steps | driving:
            # Driving no row on, it acts beside the last (a phosphatase, a second source): what it
            # alone makes is made nowhere, what it alone uses up no longer lost.
            if not isinstance(over[i], Complex):
                forms += [{"agent": a.to_json(), "any": True, "beside": True} for a in made
                          if not any(x.name == a.name for x in taken)]
                forms += [{"agent": x.to_json(), "any": True, "amount": True} for x in taken
                          if not any(a.name == x.name for a in made)]
            continue
        for a in made:
            before = next((x for x in taken if x.name == a.name), None)
            if before is None:
                # A catalyst a row gives back goes round (``kept``, :func:`influence.given_back`),
                # but a molecule it joins others into (ES of `E + S -> ES`).
                if not (a.name in kept and any(g == i and _n(a.name) in v
                                               for (g, _), v in gives.items())):
                    forms.append({"agent": a.to_json(), "any": True, "fed": True})
            elif isinstance(over[i], Complex):  # read as driving, its bond is made in no state
                forms.append({"agent": (started(a) if i in steps else a).to_json(),
                              "any": False})
            else:  # the states it turns, the bonds it makes (A{!B} of `A + B -> A{!B}`)
                bonds = [deepcopy(c) for c in a.bound_conditions
                         if c.is_bound and not _bound_to(before, c.agent.name)]
                if (changed := _changed(before, a)) or bonds:
                    x = _with_facets(before, a, changed)
                    x.bound_conditions = [c for c in x.bound_conditions if not any(
                        c.agent.name == d.agent.name for d in bonds)] + bonds
                    # and what the form it takes, as written, holds of a row before (C{!AB} of `K
                    # phosphorylates C{!AB} at S1`, the pT185 of ERK{pT185, pY187})
                    for t in (t for t in _bound_both(over[i])[0] if t.name == a.name):
                        x = _with_facets(x, t, {k for k in _facets(t).keys() - _facets(x).keys()
                                                if k[0] != "activity"} - changed)
                        x.bound_conditions += [deepcopy(c) for c in t.bound_conditions
                                               if c.is_bound and not _bound_to(x, c.agent.name)]
                    forms.append({"agent": started(x).to_json(), "any": False})
        if i not in steps:
            forms += [{"agent": x.to_json(), "any": True, "amount": True} for x in taken
                      if not any(a.name == x.name for a in made)]

    def fed(a: Agent) -> dict | None:
        """``a`` made new, :func:`started`, unless the reaction has it so (D of `A -> B + D`
        before `B -> C`); any form, where the reaction has none of its molecule."""
        if a.name not in left:
            return {"agent": Agent(a.name).to_json(), "any": True}
        a = started(a)
        return None if any(x.name == a.name and _states(x) == _states(a) for x in reaction) else {
            "agent": a.to_json(), "any": False}

    return [
        f for f in (fed(Agent._from_json(f["agent"])) if f.get("fed") else f for f in forms)
        if f is not None and not (
            (f.get("amount") or f.get("beside")) and Agent._from_json(f["agent"]).name in left)
        and not (not f["any"] and any(  # the reaction's own form
            x.name == (a := Agent._from_json(f["agent"])).name and _states(x) == _states(a)
            for x in reaction))
    ]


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
        a, b = _states(x), _states(agent)
        if acts:
            return bool(a.keys() & b.keys()) and all(a[k] == b[k] for k in a.keys() & b.keys())
        return bool(b) and all(a.get(k) == v for k, v in b.items())

    def amount(taken, given, form: dict) -> bool:
        name = _n(Agent._from_json(form["agent"]).name)
        took, gave = {_n(x.name) for x in taken}, {_n(x.name): e for x, e in given}
        return (name in gave and (gave[name] < 0 or name not in took)) or (
            name in took and name not in gave)

    stmts = {row[2]: row[0] for row in rows}
    ends = {e.joint: e for e in emissions if e.joint}

    def met(own: tuple[str, ...], agent: Agent) -> bool:
        """Whether ``agent`` is seeded, from any side, or made by a rule but the ``own``."""
        form = {"agent": agent.to_json(), "any": False}
        return any(fresh(y, form) for x in made.values() for y in sides(x)) or any(
            _makes(model, rule, agent, 1, forward=True) for rule in model.rules
            if rule.name not in own)

    # Each reaction as the model builds it: what takes part in it (its statement, else its
    # composite), the agents it reads, its prefix and binding, and the name of a chain's catalyst,
    # folded out of its rule (MEK of RAF -> MEK -> ERK).
    built: list[tuple[Statement | Composed, list[Agent], str, tuple[str, ...], set[str]]] = []
    for (stmt, _, prefix, *_), emission in zip(rows, emissions):
        joint = emission.joint or (prefix,)
        if prefix != joint[-1]:
            continue
        c, changes = _subject(stmt), {_n(x.name) for x in _changes(stmt)}
        out = {_n(c.name)} - changes if c is not None and emission.folded else set()
        named = [x for x in named_agents(stmt) if not (emission.reaction and _n(x.name) in changes)
                 and _n(x.name) not in out]
        named += [Agent._from_json(a) for given in emission.implied.values() for a in given]
        built.append((Composed.from_json(emission.reaction) if emission.reaction else stmt, named,
                      prefix, joint, out))
    for emission in emissions:
        for form in emission.folded_forms:
            # Made by its own rows bound again (`k` alone beside `k+z`), a row acting on it has it.
            made_ = not form.get("amount") and any(
                _makes(model, model.rules[r], Agent._from_json(form["agent"]), 1, True)
                for other in emissions if (joint := tuple(other.joint or (other.prefix,)))
                != tuple(emission.joint) and set(joint) <= set(emission.joint)
                for r in other.rules if r in model.rules.keys())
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
                    hit = not made_ and (any(touches(x, form, True) for x in taken) or any(
                        touches(x, form, False) for x in named)) or any(
                        fresh(a, form) if e > 0 and _n(a.name) not in names
                        else touches(a, form, True) for a, e in given if e > 0 or not made_)
                label = f"row {prefix!r}" if len(joint) == 1 else f"binding {JOIN.join(joint)!r}"
                if hit and label not in rows_:
                    rows_.append(label)
            # Read by its rules too: a scheme's may make more than its rows claim.
            for other in emissions:
                joint = other.joint or (other.prefix,)
                label = f"row {joint[0]!r}" if len(joint) == 1 else f"binding {JOIN.join(joint)!r}"
                if label not in rows_ and not set(joint) & set(emission.joint) and any(
                        _makes(model, model.rules[r], Agent._from_json(form["agent"]), e)
                        for r in other.rules if r in model.rules.keys()
                        for e in ((1,) if form.get("read") or made_ else (1, -1))):
                    rows_.append(label)
            if form.get("read"):
                seeds = species = []
            elif form.get("amount"):
                name = _n(Agent._from_json(form["agent"]).name)
                own = [n for n, x in made.items() if any(_n(y.name) == name for y in sides(x))]
                over = tuple(stmts[p] for p in emission.joint)
                seeds, how = [n for n in own if n in varying], " at what the conditions set"
                if not seeds and not all(met((), x) for x in _starts_as(over, name, model)):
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
            fix = (["join those rows into the binding where they drive its reaction, or bind "
                    "the rows forming what they need in a binding of their own too"]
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
                    f"binding {key!r}: its rate reads `{agent}` nowhere, so its reaction would not "
                    f"follow that amount, but {uses}. "
                    + ", ".join(["Read it in the rate by its role", *fix, "or bind the rows apart"])
                )
            raise MechanismError(
                f"binding {key!r} folds `{agent}` away" + (", every form of it," if form["any"]
                                                          else "")
                + f" as a step of one reaction, so no rule makes it, but {uses}. "
                + f"{', '.join(fix).capitalize()}, or bind the conversion that makes it apart"
            )

    for end in ends.values():
        if stuck := _unstarted(tuple(stmts[p] for p in end.joint), partial(met, end.rules),
                               model, {end.joint.index(p) for p in end.steps}):
            j, agent, by, beside = stuck
            named = ", ".join(repr(end.joint[h]) for h in by)
            forms_ = f"row{'s' * (len(by) > 1)} {named} form{'s' * (len(by) == 1)}"
            # A row of the binding making it in another form (CIT made where it starts, taken from
            # the mitochondria).
            other = next(((p, m) for i, p in enumerate(end.joint) if i != j
                          for m, e in taken_and_made(stmts[p])[1]
                          if e > 0 and m.name == agent.name), None)
            raise MechanismError(
                f"binding {JOIN.join(end.joint)!r}: row {end.joint[j]!r} needs "
                f"`{_agent_said(agent)}`, which " + (
                    f"only {forms_}, folded beside it, so no rule forms it and nothing seeds it: "
                    f"the reaction would never run. Bind {named} apart, or declare it in `seeds`"
                    if by and beside else
                    f"only {forms_}, each waiting on what the others form: nothing starts them, so "
                    "as rows of their own they would never fire, which folded into the reaction no "
                    "rule shows. Declare it in `seeds`, or bind the rows apart" if by else
                    "no row that fires forms and nothing seeds, so as a row of its own it would "
                    "never fire, which folded into the reaction no rule shows. " + (
                        f"Row {other[0]!r} makes `{_agent_said(other[1])}`"
                        + (" where it starts" if other[1].location is None else "")
                        + ": write one form for both" if other else "Add the row that forms it")
                    + ", declare it in `seeds`, or bind the row apart"))


def _rebuild(rule: pysb.Rule, model: pysb.Model, composed: Composed) -> None:
    """``rule`` taking and making what ``composed`` does, no catalyst among them, each agent
    written as :func:`agent_pattern` writes it: a molecule the rule makes new, in full."""
    lhs = [pysb.ComplexPattern(agent_pattern(model, a), None) for a in composed.takes]
    carried = Counter(mp.monomer.name for cp in lhs for mp in cp.monomer_patterns)

    def fresh(name: str) -> bool:
        carried[name] -= 1
        return carried[name] < 0

    rhs = [pysb.ComplexPattern(agent_pattern(model, a, fresh), None)
           for a, e in composed.makes if e > 0]
    rule.reactant_pattern, rule.product_pattern = ReactionPattern(lhs), ReactionPattern(rhs)
    rule.rule_expression = RuleExpression(rule.reactant_pattern, rule.product_pattern, False)


def _fold(rule: pysb.Rule, folded: set[str]) -> None:
    """``rule``, the reaction a chain folds into, without its catalysts, ``folded`` (MEK of RAF ->
    MEK -> ERK), each written alike on both sides, alone or a complex of folded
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


def _read(over: tuple[Statement, ...], back: dict[int, set[int]]) -> tuple[Statement, ...]:
    """Each row of a chain ``over`` as it reads it (:func:`_as_read`) through the rows but the last:
    not through a way back (``back``, :func:`_roles`), nor a way back through what it turns
    back."""
    return tuple(_as_read(s, [o for j, o in enumerate(over[:-1]) if j not in back
                              and j not in back.get(i, ())]) for i, s in enumerate(over))


def _as_read(stmt: Statement, made) -> Statement:
    """``stmt`` as a chain reads it: without each state another statement of ``made`` makes on its
    agents (:func:`_without_made`), but one ``stmt`` turns too (an input of it, :func:`_links`),
    one making a state it makes (a second source: `K phosphorylates S at S1` beside `S{-pS1} ->
    S{pS1} by J`) or one taking what ``stmt`` makes (E{pS1} given back by `ES -> E{pS1} + P`
    after `E{pS1} + S -> ES`), a transphosphorylation's partner bond kept, its claim's. A molecule
    it makes new it makes in the states it writes."""
    from .statements import taken_and_made

    given = _given(*_bound_both(stmt))
    made = [m for m in made if m is not stmt and "input" not in _links(m, stmt) and not (
        isinstance(stmt, Conversion) and any(
            _one(x, y) and c and d and c & d for x, c in _given(*_bound_both(m))
            for y, d in given))]
    taken = {a.name for a in taken_and_made(stmt)[0]}
    new = {a.name for a, e in taken_and_made(stmt)[1] if e > 0} - taken

    def anew(m: Statement) -> set[str]:
        """What ``m``, taking what ``stmt`` makes, makes new from it."""
        return {a.name for a, e in taken_and_made(m)[1] if e > 0} - {
            a.name for a in taken_and_made(m)[0]} if "takes" in _links(stmt, m) else set()

    def read(a: Agent) -> Agent:
        return _without_made(a, [m for m in made if a.name not in anew(m) and (
            a.name not in new or isinstance(m, _CONTROL))])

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
    conversion) or makes it new in, a bond to a partner it binds, or its want where one lets it go
    (NFKB{~IKB} of `IKB{!NFKB} is degraded` is NFKB{!IKB}); an activity a control row turns
    either way, its input. The form the rows making it so take it in, as read, as far as they agree, is
    kept: `M{pS1}` that only `K phosphorylates M{mut:V600E}` makes is `M{mut:V600E}`, the active K
    of `X activates K{pS5}` is `K{pS5}`."""
    from .statements import taken_and_made

    froms, stripped = [], set()
    for stmt in made:
        has = _facets(agent)
        strip = {k for k, v in (_turns(stmt) | _made_states(stmt)).get(agent.name, {}).items()
                 if k in has and (has[k] == v or isinstance(stmt, _CONTROL))}
        if isinstance(stmt, _CONTROL):
            if ("activity", getattr(agent.activity, "activity_type", None)) in strip and (
                    agent.activity.is_active) and _turn(stmt)[2] is True:
                froms.append(_without_made(_object(stmt), [m for m in made if m is not stmt]))
        elif strip:  # as read in turn: `M{pS5, @nucleus}` a phosphorylation and a move make
            froms += [_without_made(t, [m for m in made if m is not stmt])
                      for t in taken_and_made(stmt)[0] if t.name == agent.name]
        stripped |= strip
        agent = _with_facets(agent, Agent(agent.name), strip)
        if isinstance(stmt, Complex) and agent.name in (names := [m.name for m in stmt.members]):
            names.remove(agent.name)  # its partners: another EGFR of `EGFR binds EGFR`
            agent.bound_conditions = [bc for bc in agent.bound_conditions
                                      if not (bc.is_bound and bc.agent.name in names)]
        else:
            taken, given = _bound_both(stmt)
            let_go = {k for m, c in _given(taken, given) if m.name == agent.name and c for k in c
                      if k[0] == "bond" and _states(m).get(k) is False is _states(agent).get(k)}
            was = [bc for t in taken if let_go and t.name == agent.name for bc in _without_made(
                t, [m for m in made if m is not stmt]).bound_conditions
                   if ("bond", _n(bc.agent.name)) in let_go]
            agent.bound_conditions = [bc for bc in agent.bound_conditions if (
                "bond", _n(bc.agent.name)) not in let_go] + deepcopy(was)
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
        taken = [r for r in alone(stmt, policy, prefix, library) if r not in emission.rules]
        clash = sorted({e.prefix for e in emissions if e is not emission and {*e.rules} & {*taken}})
        if emission.rules and not clash:
            continue
        stmt_type = type(stmt).__name__
        others = [f"`{p}`" for t, p in sorted(library) if t == stmt_type and p != policy
                  and alone(stmt, p, prefix, library)]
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


def _role_of(roles: Iterable[tuple[str, Agent]], agent: Agent) -> str | None:
    """How a joint binding's rate names ``agent``, of its ``roles``
    (:func:`schemes._agents`): the bare role holding that form, else one by position."""
    found = sorted((t for t, a in roles if _form(a) == _form(agent)),
                   key=lambda t: (bool(re.search(r"_\d+$", t)), t))
    return found[0] if found else None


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
        held: dict[str, str] = {}
        for condition in a.bound_conditions:
            site, name = get_binding_site_name(condition.agent), condition.agent.name
            if condition.is_bound and held.setdefault(site, name) != name:
                raise MechanismError(
                    f"{a.name} is asked bound to {held[site]} and {name} at once, and the model "
                    f"gives it one site for both (`{site}`), named after either: rename one, or "
                    "ask for one of them")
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
    complete([rule])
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
    Schemes and joint rates still read the agents as written."""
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


def _degradation(stmt: Statement, model: pysb.Model, prefix: str) -> Emission:
    """``k·[subj]·[obj]``, INDRA's degradation, but what the obj is bound to is let go, not
    deleted with it (a ligand degraded while bound leaves its receptor behind)."""
    emission = _indra_default(stmt, model, prefix)
    for name in emission.rules:
        model.rules[name].delete_molecules = True
    return emission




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
