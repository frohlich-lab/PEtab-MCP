"""Mechanisms as PySB rules over a statement's roles: read off a library entry, or written new.

A *scheme* is one PySB rule per line in PySB's own shorthand, with the molecules named by the
statement type's ROLES rather than by agents, so one scheme applies to every statement of that
type::

    enz(sub=None) + sub(enz=None, mod='off') >> enz(sub=1) % sub(enz=1, mod='off') @ kf
    enz(sub=1) % sub(enz=1, mod='off') >> enz(sub=None) + sub(enz=None, mod='on') @ kc
    enz(sub=1) % sub(enz=1) >> enz(sub=None) + sub(enz=None) @ kr

- A molecule is a role (``enz``, ``sub``, ``subj``, ``obj``; a list role by position,
  ``members_0``, or by its own name when the statement gives it one agent), each the agent the
  row writes there, in the states it writes (of a Conversion or PopulationTransition, written
  bare, the whole complex, its partners in theirs); or, by its name, another agent the statement
  names:
  a partner a role is written bound or not bound to (``C`` of ``enz{~C}``), in the states written
  there. No other molecule: a mechanism reads only its statements' agents
  (:func:`statements.named_agents`), and a row naming another is refused
  (:func:`mechanisms.refuse_unnamed`); what else drives a reaction is a row of its own, joined to
  it in one binding, whose scheme is one ``>>`` rule over both (:func:`joint_scheme`).
- A site is ``mod``, the statement's own modification (``'off'``, ``'on'``); ``act``, the role's
  activity (``'inactive'``, ``'active'``): the statement's ``obj_activity`` on its object, the
  activity the modification implies on an enzyme (``kinase`` for a phosphorylation); a role's
  name, the binding site for that partner; or any other name, taken as written.
  Written with a state, a site is one its molecule has, in a state it takes (``mod`` and ``act``
  always are), or one the scheme adds with every state it takes, the one it starts in first,
  under a name that is no slip of one the molecule has. A molecule without the site ``act``
  names is refused, naming the activity it has, rather than ``act`` read as that one: a row
  giving the molecule a second activity would then re-point the scheme with no edit to it.
- A site's value is a state, a bond number, ``None`` (free), ``ANY`` (bound to something) or
  ``WILD``; a ``(state, bond)`` pair is both. ``>>`` is one-way, ``|`` both ways, ``%`` joins a
  complex, ``None`` is nothing.
- ``@`` gives the rate: one for ``>>``, two for ``|``. A rate is an expression over the
  definition's ``parameters`` (each minted per row as ``<prefix>_<name>`` and shared or fixed
  like any, ``kf=k_on`` in the row's binding), ``amount(<pattern>)`` (the amount of what the pattern of
  those molecules matches), ``time``, exp/log/sqrt and ``piecewise(value, condition, ...,
  otherwise)``; BioNetGen multiplies it by every reactant's amount, an enzyme's written on the left
  too. A name a rate does not declare is refused: a parameter the
  problem ships or a condition input enters through a row's binding.
  ``delete_molecules`` after the rates removes only the molecules that vanish, not their complex.

:func:`describe` writes any library entry this way, from a statement of placeholder agents named
by role, and :func:`rate_parameters` reads the parameters it names; :func:`compile_scheme` turns a
scheme and those parameters into a library entry. The two invert each other: an entry's
description, compiled, builds the same rules (``tests/test_schemes.py``).
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace

import pysb
import sympy
from indra.assemblers.pysb.assembler import _n, get_site_pattern, mod_acttype_map
from indra.assemblers.pysb.sites import get_binding_site_name, get_mod_site_name, states
from indra.statements import (
    Agent,
    BoundCondition,
    Gap,
    Gef,
    Modification,
    RegulateActivity,
    Statement,
    get_statement_by_name,
)
from pysb import ANY, WILD
from pysb.core import ReactionPattern, RuleExpression, time

from .errors import MechanismError
from .statements import JOIN, name_key, named_agents, roles

MOD, ACT = "mod", "act"
_OFF_ON = ("off", "on")
_ACTIVITY = ("inactive", "active")
_FUNCTIONS = {"exp": sympy.exp, "log": sympy.log, "sqrt": sympy.sqrt}
#: The operators a rate takes (``^`` is a power).
_ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.BitXor)
_SITE_VALUE_NAMES = {"None": None, "ANY": ANY, "WILD": WILD}


# ------------------------------------------------------------------------------- reading
@dataclass(frozen=True)
class Molecule:
    name: str
    sites: tuple[tuple[str, object], ...]  # (site, value); value as PySB takes it


@dataclass(frozen=True)
class Line:
    lhs: tuple[tuple[Molecule, ...], ...]  # complexes, each its molecules
    rhs: tuple[tuple[Molecule, ...], ...]
    reversible: bool
    rates: tuple[str, ...]
    delete_molecules: bool
    text: str  # its rule as written


def parse(text: str) -> list[Line]:
    """The scheme's lines, a comment (``# ...``) none of them. Raises :class:`MechanismError` naming
    the line that does not read."""
    lines = []
    for number, raw in enumerate(re.split(r"[\n;]", re.sub("#.*", "", text)), 1):
        if not (raw := raw.strip()):
            continue
        try:
            lines.append(_line(raw))
        except (SyntaxError, MechanismError, ValueError) as exc:
            raise MechanismError(f"scheme line {number} ({raw!r}): {exc}") from None
    if not lines:
        raise MechanismError("the scheme has no rules")
    return lines


def _line(raw: str) -> Line:
    if "@" not in raw:
        raise MechanismError("give the rate after `@`, e.g. `... >> enz(sub=1) % sub(enz=1) @ kf`")
    rule, rates = raw.split("@", 1)
    rates = rates.strip()
    delete = rates.endswith("delete_molecules")
    if delete:
        rates = rates[: -len("delete_molecules")].rstrip().rstrip(",").rstrip()
    rate_list = [r.strip() for r in _split_top(rates, ",") if r.strip()]
    tree = ast.parse(rule.strip(), mode="eval").body
    if not isinstance(tree, ast.BinOp) or not isinstance(tree.op, (ast.RShift, ast.BitOr)):
        raise MechanismError("a rule is `reactants >> products` or `reactants | products`")
    reversible = isinstance(tree.op, ast.BitOr)
    if len(rate_list) != (2 if reversible else 1):
        raise MechanismError(
            f"a `{'|' if reversible else '>>'}` rule takes {2 if reversible else 1} rate(s) after "
            f"`@`, got {rate_list}"
        )
    lhs, rhs = _side(tree.left), _side(tree.right)
    _refuse_open_bonds(lhs), _refuse_open_bonds(rhs)
    return Line(lhs, rhs, reversible, tuple(rate_list), delete, rule.strip())


def _split_top(text: str, sep: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in text:
        depth += ch == "("
        depth -= ch == ")"
        if ch == sep and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return out + [cur]


def _side(node) -> tuple[tuple[Molecule, ...], ...]:
    if isinstance(node, ast.Constant) and node.value is None:
        return ()
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _side(node.left) + _side(node.right)
    return (_complex(node),)


def _complex(node) -> tuple[Molecule, ...]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return _complex(node.left) + _complex(node.right)
    return (_molecule(node),)


def _molecule(node) -> Molecule:
    if isinstance(node, ast.Name):
        return Molecule(node.id, ())
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)) or node.args:
        raise MechanismError(f"{ast.unparse(node)!r} is no molecule: write `name(site=value, ...)`")
    return Molecule(node.func.id, tuple((kw.arg, _value(kw.value)) for kw in node.keywords))


def _value(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int)) and not isinstance(
        node.value, bool
    ):
        return node.value
    if isinstance(node, ast.Constant) and node.value is None:
        return None
    if isinstance(node, ast.Name) and node.id in _SITE_VALUE_NAMES:
        return _SITE_VALUE_NAMES[node.id]
    if isinstance(node, ast.Tuple) and len(node.elts) == 2:
        return (_value(node.elts[0]), _value(node.elts[1]))
    raise MechanismError(f"site value {ast.unparse(node)!r}: a state, a bond number, None, ANY, WILD")


def _bond(value) -> int | None:
    value = value[1] if isinstance(value, tuple) else value
    return value if isinstance(value, int) else None


def _refuse_open_bonds(side: tuple[tuple[Molecule, ...], ...]) -> None:
    """Refuse a bond number that is not on exactly two sites of its complex, which PySB refuses
    only once a row builds the rule, in an exception of its own."""
    ends = [
        [(f"{m.name}({s}={v!r})", _bond(v)) for m in complex_ for s, v in m.sites
         if _bond(v) is not None]
        for complex_ in side
    ]
    for i, here in enumerate(ends):
        for bond in {b for _, b in here}:
            on = [text for text, b in here if b == bond]
            if len(on) == 2:
                continue
            apart = [text for j, other in enumerate(ends) if j != i for text, b in other if b == bond]
            if len(on) == 1 and len(apart) == 1:
                raise MechanismError(
                    f"bond {bond} joins `{on[0]}` and `{apart[0]}`, which `+` writes as two "
                    f"complexes: join them with `%`, `{on[0]} % {apart[0]}`"
                )
            raise MechanismError(
                f"bond {bond} is on {len(on)} site(s) of its complex ({', '.join(on)}), not two: "
                "a bond number is on the two sites it joins, in one complex, as `A(b=1) % B(a=1)`"
            )


def role_agents(stmt: Statement) -> dict[str, Agent]:
    """Each role the statement fills, by name: a list role by position and, holding one agent,
    by its own name too."""
    agents = {}
    for role in stmt._agent_order:
        value = getattr(stmt, role, None)
        if isinstance(value, Agent):
            agents[role] = value
        elif isinstance(value, list):
            agents |= {f"{role}_{i}": a for i, a in enumerate(value)}
            if len(value) == 1:
                agents[role] = value[0]
    return agents


def _by_name(*over: Statement) -> dict[str, Agent]:
    """Every agent the statements name (:func:`statements.named_agents`), by its molecule name, in
    the states and bonds all that share one write."""
    from .mechanisms import _in_common

    agents: dict[str, Agent] = {}
    for agent in (a for stmt in over for a in named_agents(stmt)):
        name = _n(agent.name)
        agents[name] = _in_common(agents[name], agent) if name in agents else agent
    return agents


def _role_names(over: tuple[Statement, ...]) -> dict[str, list[Agent]]:
    """Each name a scheme over ``over`` reads a role's agent by, to the agents it stands for: one
    statement's roles (:func:`role_agents`); for the statements a joint binding joins, each role
    by its statement's position (``sub_1``), bare for every statement filling it, and a list
    role's agent by its own position, then its statement's (``obj_from_0_1``), so a position
    alone (``obj_from_0``) is always its statement's; bare, a list role holding several stands for
    each."""
    names: dict[str, list[Agent]] = {}
    for i, stmt in enumerate(over):
        for role, agent in (filled := role_agents(stmt)).items():
            if len(over) == 1 or role in stmt._agent_order:
                names.setdefault(role, []).append(agent)
            elif (base := role.rpartition("_")[0]) not in filled:
                names.setdefault(base, []).append(agent)
            if len(over) > 1:
                names.setdefault(f"{role}_{i}", []).append(agent)
    return names


def _agents(over: tuple[Statement, ...]) -> dict[str, Agent]:
    """The role names (:func:`_role_names`) that stand for one agent, each to it: a bare role the
    joined statements fill alike."""
    return {
        name: given[0] for name, given in _role_names(over).items()
        if len({name_key(a) for a in given}) == 1
    }


def own_role(over: tuple[Statement, ...], i: int, agent: Agent) -> str | None:
    """How a scheme over the rows ``over`` writes ``agent`` by its role in row ``i``: bare where the
    rows fill the role alike."""
    agents, key = _agents(over), name_key(agent)
    mine = [r for r, a in role_agents(over[i]).items() if name_key(a) == key]
    mine = [r for r in mine if r.startswith(mine[0].rstrip("_0123456789"))]
    return next((r for r in mine if r in over[i]._agent_order and r in agents),
                f"{mine[-1]}_{i}" if mine else None)


def taken_roles(over: tuple[Statement, ...], i: int) -> list[tuple[Agent, str]]:
    """What row ``i`` of ``over`` takes, each as a scheme writes it: its role there
    (:func:`own_role`), in the states the row turns; none of what one before it holds bound."""
    from .mechanisms import _bound_both, _bound_to, _plain, _states

    def written(t: Agent, a: Agent) -> str:
        was = _plain(get_site_pattern(a))
        return ", ".join(f"{site}={(at[0] if isinstance(at, tuple) else at)!r}" for site, at in
                         sorted(_plain(get_site_pattern(t)).items()) if site not in was)

    taken: list[Agent] = []
    for t in _bound_both(over[i])[0]:
        if not any(_bound_to(t, x.name) and _bound_to(x, t.name) for x in taken):
            taken.append(t)
    return [(t, role) for t in taken if (role := next((
        f"{name}({written(t, a)})" for a in role_agents(over[i]).values()
        if a.name == t.name and _states(a).items() <= _states(t).items()
        and (name := own_role(over, i, a))), None))]


def _which(over: tuple[Statement, ...], name: str) -> tuple[Statement, str]:
    """The statement and role a molecule ``name`` reads: a joined statement's by its position
    (``sub_1``), else the first statement's."""
    if len(over) > 1 and (m := re.fullmatch(r"(\w+)_(\d+)", name)) and int(m[2]) < len(over):
        return over[int(m[2])], m[1]
    return over[0], name


def _mod_of(over: tuple[Statement, ...], site: str) -> Statement | None:
    """The statement whose own modification ``site`` names: ``mod`` one statement's, ``mod_1`` the
    joined statement's at that position; ``None`` for any other site."""
    if len(over) == 1:
        return over[0] if site == MOD else None
    if site == MOD:
        raise MechanismError(
            f"`{MOD}` in a scheme over {len(over)} rows: name each row's own modification by its "
            f"position, {', '.join(f'`{MOD}_{i}`' for i in range(len(over)))}")
    if not (m := re.fullmatch(rf"{MOD}_(\d+)", site)):
        return None
    if int(m[1]) >= len(over):
        raise MechanismError(f"`{site}`: the binding joins {len(over)} rows")
    return over[int(m[1])]


def _activity(over: tuple[Statement, ...], role: str) -> str | None:
    """The site ``act`` names on ``role`` (:func:`_activity_site`), one across the statements
    filling a bare role."""
    stmt, base = _which(over, role)
    if len(over) == 1 or base != role:
        return _activity_site(stmt, base)
    found = {_activity_site(s, role) for s in over} - {None}
    if len(found) > 1:
        raise MechanismError(
            f"`{ACT}` on {role} names {sorted(found)} in the joined rows: write {role} by its "
            f"row's position (`{role}_0`)")
    return next(iter(found), None)


#: How a row names a role its statement type may leave empty, said where a mechanism reads it.
ROLE_IN_ROW = {
    "subj": "`E increases B`, `E decreases B` and `A -> B by E` name a subject `E`; `B is produced`, "
    "`B is degraded` and `A -> B` name none",
    "enz": "`E phosphorylates B` names an enzyme `E` (every modification alike); `B is "
    "phosphorylated` names none",
}


def empty_role(prefix: str, reads: str, stmt: Statement, role: str) -> str:
    """Row ``prefix``'s mechanism (``reads`` says where) reading ``role``, which ``stmt`` leaves
    empty: what the row says, and how a row names one."""
    from .notation import statement_text

    try:
        said = f"`{statement_text(stmt.to_json())}`"
    except ValueError:  # what the notation cannot write
        said = "its statement"
    return (
        f"row {prefix!r}: {reads} reads `{role}`, which {said} leaves empty. "
        + (f"{ROLE_IN_ROW[role]}. " if role in ROLE_IN_ROW else "")
        + "Name it in the row, or bind a mechanism that does not read it"
    )


def _molecule_agent(over: tuple[Statement, ...], name: str, agents: dict[str, Agent]) -> Agent:
    """The agent a scheme's molecule ``name`` is: a role's, or another the statements name."""
    agent = agents.get(name) or _by_name(*over).get(name)
    if agent is None:
        if each := sorted(k for k in agents if k.startswith(f"{name}_")):
            raise MechanismError(
                f"`{name}` names no one agent of the joined rows: write its item, then its row's "
                f"position: {' or '.join(f'`{k}`' for k in each)}")
        raise MechanismError(f"the statement gives no {name}")
    return agent


def _mod_states(stmt: Statement) -> tuple[str, str] | None:
    return tuple(states[stmt._get_mod_condition().mod_type]) if isinstance(stmt, Modification) else None


def _activity_site(stmt: Statement, role: str) -> str | None:
    """The site ``act`` names on ``role``: the statement's object activity (a GEF's or GAP's
    ``gtpbound``), an enzyme's implied activity, or the activity a subject is written with
    (INDRA's default ``activity``)."""
    if isinstance(stmt, RegulateActivity) and role == "obj":
        return stmt.obj_activity
    if isinstance(stmt, (Gef, Gap)) and role == "ras":
        return "gtpbound"
    if isinstance(stmt, Modification) and role == "enz":
        return mod_acttype_map.get(type(stmt), "activity")
    agent = role_agents(stmt).get(role) or _by_name(stmt).get(role)
    if agent is not None:
        return agent.activity.activity_type if agent.activity else "activity"
    return None


def _site_name(over: tuple[Statement, ...], role: str, site: str, agents: dict[str, Agent]) -> str:
    if (stmt := _mod_of(over, site)) is not None:
        if not isinstance(stmt, Modification):
            raise MechanismError(
                f"`{site}` is a modification statement's own site, and {type(stmt).__name__} is "
                "none: write the site itself (`Y1068='u'`, `Y1068='p'`)")
        return get_mod_site_name(stmt._get_mod_condition())
    if site == ACT:
        name = _activity(over, role)
        if name is None:
            raise MechanismError(f"`{ACT}` names no activity on {role}")
        return name
    # A molecule by its name, `TP53(enz=None)`, may write one the rows call ENZ, not the role.
    if site in agents and (role in agents or all(
            get_binding_site_name(a) != site for s in over for a in named_agents(s))):
        return get_binding_site_name(agents[site])
    return site


def _site_value(over: tuple[Statement, ...], site: str, value):
    """``mod`` and ``act`` states as PySB writes them for these statements."""
    if isinstance(value, tuple):
        return (_site_value(over, site, value[0]), value[1])
    if (stmt := _mod_of(over, site)) is not None and isinstance(value, str):
        if value not in _OFF_ON:
            raise MechanismError(f"`{site}` is 'off' or 'on', not {value!r}")
        return _mod_states(stmt)[_OFF_ON.index(value)]
    if site == ACT and isinstance(value, str) and value not in _ACTIVITY:
        raise MechanismError(f"`{ACT}` is 'inactive' or 'active', not {value!r}")
    return value


# ------------------------------------------------------------------------------- compiling
@dataclass(frozen=True)
class _Rate:
    names: tuple[str, ...]  # parameters
    amounts: tuple[str, ...]  # amount(...) patterns, as written
    text: str
    #: amount(...) patterns written in the row notation (`A{pS10}`), each read in ``text`` as
    #: the name `__agent<k>`
    agents: tuple[str, ...] = ()


def _notation_amounts(text: str) -> tuple[str, tuple[str, ...]]:
    """``text`` with every ``amount(<pattern in the row notation>)`` replaced by ``__agent<k>``,
    and those patterns. The notation's braces are no Python, so before this a rate reading
    `amount(A{pS10})` did not parse at all."""
    out, agents, i = [], [], 0
    while (j := text.find("amount(", i)) >= 0:
        depth, k = 0, j + len("amount")
        for k in range(j + len("amount"), len(text)):
            depth += {"(": 1, ")": -1}.get(text[k], 0)
            if depth == 0:
                break
        if depth:  # unbalanced: left as written, for the parse below to refuse
            break
        inner = text[j + len("amount("):k]
        if "{" in inner:
            out.append(text[i:j] + f"__agent{len(agents)}")
            agents.append(inner.strip())
        else:
            out.append(text[i:k + 1])
        i = k + 1
    out.append(text[i:])
    return "".join(out), tuple(agents)


class _SpeltFloats(ast.NodeTransformer):
    """Each float of the parsed ``text`` as it is spelt there: written out from its value,
    `1e-400` is 0."""

    def __init__(self, text: str):
        self.text = text

    def visit_Constant(self, node):
        spelt = ast.get_source_segment(self.text, node)
        return ast.Name(spelt) if isinstance(node.value, float) else node


def _rate(text: str) -> _Rate:
    """A rate's parameters (its names outside ``amount()``) and its ``amount()`` patterns. Its
    ``text`` is the tree checked here, written out: in the agent's spelling a pattern
    (`amount( sub )`) was not found again, and sympy evaluated it."""
    written = text
    text, agents = _notation_amounts(text)
    python = text.replace("^", "**")
    try:
        tree = ast.parse(python, mode="eval").body
    except SyntaxError:
        raise MechanismError(
            f"rate {written!r} does not read: an expression over the rate's parameters, `time`, "
            "exp/log/sqrt/piecewise and `amount(<molecule>)`, the molecule written as in a row "
            "(`amount(A{pS10})`) or as in the scheme (`amount(sub(mod='on'))`)"
        ) from None
    names: list[str] = []
    amounts: list[str] = []

    def visit(node) -> None:
        if isinstance(node, ast.Call):
            fn = getattr(node.func, "id", None)
            if fn == "amount":
                if len(node.args) != 1 or node.keywords:
                    raise MechanismError(f"rate {text!r}: amount() takes one pattern")
                try:
                    _refuse_open_bonds((_complex(node.args[0]),))
                except MechanismError as exc:
                    raise MechanismError(f"rate {text!r}: {exc}") from None
                amounts.append(ast.unparse(node.args[0]))
                return  # its names are molecules and sites
            if fn == "piecewise":
                values, conditions = node.args[::2], node.args[1::2]
                if node.keywords or not conditions or not all(
                        isinstance(c, ast.Compare) and len(c.ops) == 1
                        and isinstance(c.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
                        for c in conditions):
                    raise MechanismError(
                        f"rate {written!r}: piecewise reads (value, condition, ..., otherwise), "
                        "each condition one comparison: `piecewise(k_0, time < t_1, k_1)`")
                for arg in [*values, *(x for c in conditions for x in (c.left, *c.comparators))]:
                    visit(arg)
                return
            if fn not in _FUNCTIONS:
                raise MechanismError(
                    f"rate {text!r}: no function {fn!r}; amount, exp, log, sqrt, piecewise"
                )
            if node.keywords or not 1 <= len(node.args) <= (2 if fn == "log" else 1):
                takes = "one argument, or a base too" if fn == "log" else "one argument"
                raise MechanismError(f"rate {text!r}: {fn}() takes {takes}")
            for arg in node.args:
                visit(arg)
        elif isinstance(node, ast.Name):
            if node.id != "time" and not node.id.startswith("__agent"):
                names.append(node.id)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, _ARITHMETIC):
            visit(node.left), visit(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            visit(node.operand)
        elif not (isinstance(node, ast.Constant) and isinstance(node.value, (int, float))):
            raise MechanismError(f"rate {text!r}: {ast.unparse(node)!r} is not allowed")

    visit(tree)
    checked = ast.unparse(_SpeltFloats(python).visit(tree))
    return _Rate(tuple(sorted(set(names))), tuple(amounts), checked, agents)


def _scheme(definition: dict, known_roles: list[str], problem_ids: dict[str, str] | None
            ) -> tuple[list[Line], list[list[_Rate]]]:
    """A definition's scheme, its rules and their rates, each name a rate reads declared."""
    from .mechanisms import refuse_rate_names, refuse_unread

    policy, declared = definition["policy"], list(definition.get("parameters") or [])
    lines = parse(definition["scheme"])
    rates = [[_rate(r) for r in line.rates] for line in lines]
    for line, line_rates in zip(lines, rates):
        for text, rate in zip(line.rates, line_rates):
            if unknown := sorted(set(rate.names) - set(declared)):
                refuse_rate_names(text, policy, unknown, [*declared, "time"], known_roles,
                                  problem_ids)
    refuse_unread(policy, declared, {n for rs in rates for r in rs for n in r.names})
    return lines, rates


@dataclass(frozen=True)
class Joint:
    """A joint binding's scheme, one rule: its reaction, and its rate, each amount by the role it is
    read by."""

    line: Line
    rate: str
    reads: tuple[str, ...]
    #: What its rule takes and gives back, by role, and its rate with these, as BioNetGen runs it
    #: (:meth:`over`).
    given: tuple[str, ...] = ()
    runs: str = ""

    def turned(self, over: tuple[Statement, ...]) -> set[tuple[str, str]]:
        """Each site it writes of an agent of the rows ``over``, ``(agent, site)``."""
        agents = _agents(over)
        named = _by_name(*over) | agents
        return {(named[m.name].name, _site_name(over, m.name, site, agents))
                for side in (self.line.lhs, self.line.rhs) for mols in side for m in mols
                if m.name in named for site, _ in m.sites}

    def over(self, over: tuple[Statement, ...], prefix: str) -> Joint:
        """This scheme of the rows ``over`` of binding ``prefix``, each amount by the first role its
        agent has there, whichever its rate writes; and its rate as BioNetGen runs it: what its rule
        takes and gives back, by whichever of its names, read by its role and out of the reaction.
        """
        from .mechanisms import _plain

        agents, given = _agents(over), []
        first: dict[str, str] = {}
        role = {name: first.setdefault(name_key(a), name) for name, a in agents.items()}
        rate = text = re.sub(r"\b[A-Za-z_]\w*", lambda m: role.get(m[0], m[0]), self.rate)
        lhs, rhs = list(self.line.lhs), list(self.line.rhs)

        def key(mols: tuple[Molecule, ...]) -> Counter:
            """The complex ``mols`` write, whichever molecule first, a role with its partners."""
            each = [(_molecule_agent(over, m.name, agents), m) for m in mols]
            out = Counter()
            for a, m in each:
                out[site_key(a, {_site_name(over, m.name, s, agents): v for s, v in m.sites})] += 1
                out.update(site_key(b.agent, {get_binding_site_name(a): ANY})
                           for b in a.bound_conditions if b.is_bound
                           and all(b.agent.name != x.name for x, _ in each))
            return out

        def site_key(a: Agent, sites: dict) -> tuple[str, frozenset]:
            """``a`` and ``sites`` as written, whichever bond a number is."""
            return a.name, frozenset((s, *(ANY if isinstance(x, int) else x for x in (
                v if isinstance(v, tuple) else (v,)))) for s, v in (
                    _plain(get_site_pattern(a)) | sites).items())

        for mols in self.line.lhs:
            if (same := next((x for x in rhs if key(x) == key(mols)), None)) is None:
                continue
            wrote = [m.name for m in (*mols, *same) if m.name in agents]
            if (name := next((role for role in (*wrote, *sorted(agents)) if key(
                    (Molecule(role, ()),)) == key(mols)), None)) is None:
                raise MechanismError(
                    f"binding {prefix!r}: its rule gives {mols[0].name} back, so its rate reads "
                    "it, as its row writes it: write one of its roles alone on both sides "
                    f"({', '.join(sorted(agents))})")
            given.append(role[name])
            lhs.remove(mols), rhs.remove(same)
            text = f"{role[name]}*({text})"
        return Joint(replace(self.line, lhs=tuple(lhs), rhs=tuple(rhs)), rate,
                     tuple(role.get(name, name) for name in self.reads), tuple(given), text)


def joint_scheme(definition: dict, known_roles: list[str],
                 problem_ids: dict[str, str] | None = None) -> Joint:
    """The scheme of a definition over the rows a joint binding joins, ``known_roles`` theirs,
    bare and by position."""
    policy = definition["policy"]
    lines, rates = _scheme(definition, known_roles, problem_ids)
    if len(lines) > 1 or lines[0].reversible:
        raise MechanismError(
            f"{policy!r}: rows joined in one binding are one reaction, so their scheme is one "
            "`>>` rule. Bind rows apart to give each its own rules")
    (line,), ((rate,),) = lines, rates

    def role(mols: tuple[Molecule, ...], said: str) -> str:
        if re.sub(r"(_\d+){1,2}$", "", mols[0].name) not in known_roles:
            raise MechanismError(
                f"{policy!r}: {said} is no role: a scheme over joined rows reads an amount by its "
                f"role ({', '.join(known_roles)})")
        if len(mols) > 1 or mols[0].sites:
            raise MechanismError(
                f"{policy!r}: {said} is read as its row writes it: write the role alone "
                f"(`{mols[0].name}`), its states and partners in the row")
        return mols[0].name

    if rate.agents:
        raise MechanismError(
            f"{policy!r}: `amount({rate.agents[0]})` is no role: a scheme over joined rows reads "
            f"an amount by its role ({', '.join(known_roles)})")
    text, reads = rate.text, []
    for pattern in rate.amounts:
        reads.append(name := role(tuple(_molecule(n) for n in _complex_nodes(pattern)),
                                  f"`amount({pattern})`"))
        text = text.replace(f"amount({pattern})", name, 1)
    return Joint(line, text, tuple(reads))


def joint_sides(over: tuple[Statement, ...], model, joint: Joint,
                full: bool = True) -> tuple[list, list]:
    """The two sides of ``joint``'s reaction over the rows ``over``, each complex as the model
    writes it; not ``full``, a molecule it makes new only as far as the scheme writes it."""
    from .mechanisms import let_go

    agents = _agents(over)
    whole = not joint.line.delete_molecules
    lhs = _pattern_side(over, model, joint.line.lhs, agents, None, whole)
    carried: dict[str, int] = {}
    for mp in (mp for cp in lhs for mp in cp.monomer_patterns):
        carried[mp.monomer.name] = carried.get(mp.monomer.name, 0) + 1
    rhs = _pattern_side(over, model, joint.line.rhs, agents, carried, whole, full)
    if whole:
        let_go(lhs, rhs)
    return lhs, rhs


def compile_scheme(definition: dict, problem_ids: dict[str, str] | None = None):
    """A library entry from ``{statement_type, policy, scheme, parameters}``: the scheme's rules,
    built for each row from its own agents (see the module docstring). A rate naming anything but
    the declared ``parameters`` is refused as :func:`mechanisms.written` refuses one, with
    ``problem_ids``."""
    stmt_type, policy = definition["statement_type"], definition["policy"]
    known_roles = roles(stmt_type)
    lines, rates = _scheme(definition, known_roles, problem_ids)
    patterns = [m for line in lines for side in (line.lhs, line.rhs) for c in side for m in c]
    patterns += [_molecule(n) for rs in rates for r in rs for a in r.amounts
                 for n in _complex_nodes(a)]

    def policy_fn(stmt, model: pysb.Model, prefix: str):
        from .mechanisms import Emission, _add, let_go

        over, mint = (stmt,), prefix
        agents = _agents(over)
        params: dict[str, pysb.Parameter] = {}
        amounts: dict[str, str] = {}
        rules = []
        for i, (line, line_rates) in enumerate(zip(lines, rates)):
            # As the library's own entries write them (:func:`mechanisms._sides`).
            whole = stmt_type in ("Conversion", "PopulationTransition") and not (
                line.delete_molecules)
            lhs = _pattern_side(over, model, line.lhs, agents, None, whole)
            carried = {}
            for cp in lhs:
                for mp in cp.monomer_patterns:
                    carried[mp.monomer.name] = carried.get(mp.monomer.name, 0) + 1
            rhs = _pattern_side(over, model, line.rhs, agents, carried, whole)
            if whole:
                let_go(lhs, rhs)
            # A `|` whose way back makes a molecule the left writes in part would make it in its
            # default state, a step no row claims (A{pS10} back to unmodified A).
            if line.reversible:
                back: dict[str, int] = {}
                for cp in rhs:
                    for mp in cp.monomer_patterns:
                        back[mp.monomer.name] = back.get(mp.monomer.name, 0) + 1
                full = _pattern_side(over, model, line.lhs, agents, back, whole)
                if part := sorted({str(w) for w, cp in zip(full, lhs) if str(w) != str(cp)}):
                    raise MechanismError(
                        f"mechanism {policy!r}: line {i + 1}, a `|`, makes on its way back "
                        f"{', '.join(part)} where its left writes less, so the way back would set "
                        "sites other rows set, a step no row claims: write their states on the "
                        "left, or write the line one way"
                    )
            values = []
            for j, rate in enumerate(line_rates):
                for name in rate.names:
                    if name not in params:
                        params[name] = pysb.Parameter(f"{mint}_{name}", 1.0, _export=False)
                        _add(model, params[name])
                values.append(_rate_value(over, model, rate, params, agents,
                                          f"{mint}_rate{i}_{j}", amounts))
            rule = pysb.Rule(
                f"{mint}_r{i}",
                RuleExpression(ReactionPattern(lhs), ReactionPattern(rhs), line.reversible),
                *values,
                delete_molecules=line.delete_molecules,
                _export=False,
            )
            _add(model, rule)
            rules.append(rule.name)
        return Emission(
            (stmt_type, policy),
            prefix,
            rules=tuple(rules),
            parameters=tuple(p.name for p in params.values()),
            amounts=amounts,
        )

    def scheme_sites(stmt, given: dict, prefix: str) -> list[tuple[Agent, str, list | None]]:
        """The sites the scheme's molecules need on each monomer, for the monomer pass. A state
        it writes is checked against ``given``, each monomer's sites and their states before any
        scheme adds its own (``{name: (sites, site_states)}``; see the module docstring). A
        molecule row ``prefix``'s statement does not name is refused, before it has a monomer."""
        from .mechanisms import refuse_unnamed

        over = (stmt,)
        agents = _agents(over)
        named = _by_name(*over)
        need = []
        added: dict[tuple[str, str], list] = {}
        # A molecule a rate reads in the row notation brings the sites its pattern names.
        read = [_notation_agent(a, over) for rs in rates for r in rs for a in r.agents]
        for agent in read:
            if _n(agent.name) not in named:
                refuse_unnamed(prefix, over, f"mechanism {policy!r}", agent)
        need += [(agent, None, None) for agent in read]
        for mol in patterns:
            if mol.name not in agents and mol.name not in named and mol.name not in known_roles:
                refuse_unnamed(prefix, over, f"mechanism {policy!r}", Agent(mol.name))
            if mol.name in known_roles and mol.name not in agents:
                raise MechanismError(
                    empty_role(prefix, f"mechanism {policy!r}", *_which(over, mol.name))
                )
            agent = _molecule_agent(over, mol.name, agents)
            sites, site_states = given.get(_n(agent.name), ((), {}))
            for site, value in mol.sites:
                value = value[0] if isinstance(value, tuple) else value
                written = f"mechanism {policy!r}: `{mol.name}({site}={value!r})`"
                modified = _mod_of(over, site)
                if modified is not None and not isinstance(modified, Modification):
                    own = _own_sites(mol.name, site, value, sites, site_states)
                    itself = f"the site itself, as {' or '.join(own)}, or " if own else ""
                    raise MechanismError(
                        f"{written}: `{site}` is a modification statement's own site, and "
                        f"{type(modified).__name__} is none. Write {itself}the modification on "
                        f"the row's agent, which every `{mol.name}` in the scheme carries; "
                        f"{_sites_text(agent.name, sites, site_states)}"
                    )
                name = _site_name(over, mol.name, site, agents)
                if isinstance(value, str):
                    state = _site_value(over, site, value)
                    if name in sites:
                        if state not in site_states.get(name, ()):
                            raise MechanismError(
                                f"{written} names a state {agent.name}'s site {name!r} does not "
                                f"take; {_sites_text(agent.name, sites, site_states)}"
                            )
                    elif modified is not None or site == ACT:
                        own = _own_sites(mol.name, site, value, sites, site_states)
                        raise MechanismError(
                            f"{written} is site {name!r}, which {agent.name} does not have; "
                            f"{_sites_text(agent.name, sites, site_states)}"
                            + (f". Write {' or '.join(own)} instead" if own else "")
                        )
                    elif state not in added.setdefault((agent.name, name), []):
                        added[(agent.name, name)].append(state)
                if modified is not None:
                    need.append((agent, name, list(_mod_states(modified))))
                elif site == ACT:
                    need.append((agent, name, list(_ACTIVITY)))
                elif isinstance(value, str):
                    need.append((agent, name, [value]))
                else:
                    need.append((agent, name, None))
            if not mol.sites:
                need.append((agent, None, None))
        for (molecule, name), taken in added.items():
            sites, site_states = given.get(_n(molecule), ((), {}))
            held = _sites_text(molecule, sites, site_states)
            others = [*sites, *(n for m, n in added if m == molecule and n != name)]
            close = [s for s in others if _near(name, s)]
            if close:
                raise MechanismError(
                    f"mechanism {policy!r} adds site {name!r} to {molecule}: did you mean "
                    f"{' or '.join(map(repr, close))}? {held}; a site the scheme adds needs a "
                    "name no other site is a slip of"
                )
            if len(taken) < 2:
                raise MechanismError(
                    f"mechanism {policy!r} adds site {name!r} to {molecule} with the one state "
                    f"{taken[0]!r}, so every {molecule} would start in it; write every state it "
                    f"takes, the one it starts in first, or name a site it has: {held}"
                )
        return need

    policy_fn.indra_policy = "default"
    policy_fn.scheme_sites = scheme_sites
    policy_fn.molecules = frozenset(m.name for m in patterns) | {
        _n(_notation_agent(a, ()).name) for rs in rates for r in rs for a in r.agents
    }
    return policy_fn


def _sites_text(molecule: str, sites, site_states) -> str:
    """``molecule``'s sites, each with its states or marked a binding site."""
    listed = ", ".join(
        f"{s} {site_states[s]}" if site_states.get(s) else f"{s} (binding)" for s in sites
    )
    return f"{molecule}'s sites are {listed}" if listed else f"{molecule} has no sites"


def _own_sites(role: str, site: str, value, sites, site_states) -> list[str]:
    """``role``'s own sites of the kind ``site`` names (an activity for ``act``, a modification for
    ``mod``), each written in the state ``value`` asks for: what to write where the molecule lacks
    the site ``site`` names."""
    if site == ACT:
        return [f"`{role}({s}={value!r})`" for s in sites if site_states.get(s) == list(_ACTIVITY)]
    on = _OFF_ON.index(value) if value in _OFF_ON else 1
    return [
        f"`{role}({s}={site_states[s][on]!r})`" for s in sites
        if site_states.get(s) in states.values()
    ]


def _near(a: str, b: str) -> bool:
    """Whether two site names read as one name mistyped: equal but for case and separators, or one
    edit apart (a letter changed, added, dropped or two swapped) when both are four letters or
    more. Names that differ only in their digits are numbered siblings, not slips: residues
    (``T308``, ``T309``), domains (``dom1``, ``dom2``)."""
    a, b = (re.sub(r"[\W_]", "", s.lower()) for s in (a, b))
    if a == b:
        return True
    if min(len(a), len(b)) < 4 or re.sub(r"\d", "", a) == re.sub(r"\d", "", b):
        return False
    if len(a) == len(b):
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        return len(diff) == 1 or (
            len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]]
            and a[diff[1]] == b[diff[0]]
        )
    short, long_ = sorted((a, b), key=len)
    return len(long_) - len(short) == 1 and any(
        long_[:i] + long_[i + 1:] == short for i in range(len(long_))
    )


def _complex_nodes(text: str):
    node = ast.parse(text, mode="eval").body
    out = []

    def walk(n):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod):
            walk(n.left), walk(n.right)
        else:
            out.append(n)

    walk(node)
    return out


def _pattern_side(over, model, side, agents, fresh, whole=False, full=True):
    """One side's ComplexPatterns. ``fresh`` (a side the rule makes: the right, and the left of a
    ``|``) counts the molecules of each monomer the other side carries; one beyond them is new,
    and written in full (:func:`mechanisms.agent_pattern`), free of all but what the scheme bonds
    it to; not ``full``, as far as the scheme writes it. ``whole``, a role is the complex its row
    writes, its partners in the states written there, but where the scheme writes that bond."""
    from .mechanisms import agent_pattern

    left = dict(fresh or {})

    def new(name: str) -> bool:
        left[name] = left.get(name, 0) - 1
        return full and fresh is not None and left[name] < 0

    out = []
    for complex_ in side:
        mps, used = [], max((bond for mol in complex_ for _, v in mol.sites if isinstance(
            bond := v[1] if isinstance(v, tuple) else v, int)), default=0)
        names = [_molecule_agent(over, mol.name, agents).name for mol in complex_]
        for at, mol in enumerate(complex_):
            agent = deepcopy(_molecule_agent(over, mol.name, agents))
            monomer = model.monomers[_n(agent.name)]
            given = {
                _site_name(over, mol.name, s, agents): _site_value(over, s, v) for s, v in mol.sites
            }
            others = names[:at] + names[at + 1:]
            if fresh is None and (other := next((bc for bc in agent.bound_conditions if (
                    v := given.get(get_binding_site_name(bc.agent), at)) is not at
                    and (v is None) == bc.is_bound
                    and not (len(over) == 1 and bc.agent.name in others)), None)):
                here, there = ("free of", "bound to")[::1 if other.is_bound else -1]
                raise MechanismError(
                    f"`{mol.name}` writes {agent.name} {here} {other.agent.name}, but its row "
                    f"writes it {there} it: write the role of a row that takes it so")
            agent.bound_conditions = [
                bc for bc in agent.bound_conditions if not bc.is_bound or not (
                    bc.agent.name in others or get_binding_site_name(bc.agent) in given)]
            made = fresh is not None and left.get(monomer.name, 0) <= 0
            mine = agent_pattern(model, agent, new, whole)
            for mp in mine:
                mp.site_conditions = {s: v + used if isinstance(v, int) else v
                                      for s, v in mp.site_conditions.items()}
            used += len(mine) - 1
            stated = {s: None if made and v is ANY else v
                      for s, v in mine[0].site_conditions.items()}
            if made and len(over) > 1 and agent.activity is None and any(
                    a.name == agent.name and a.activity is not None
                    for s in over for a in s.real_agent_list()) and (site := next((
                        x for x, v in monomer.site_states.items()
                        if v == list(_ACTIVITY) and x not in given), None)):
                raise MechanismError(
                    f"`{mol.name}` makes {agent.name} new and leaves out its {site}, which a row "
                    f"of its binding writes: write `{site}='active'` or `{site}='inactive'` on it")
            if fresh is None and (other := next((site for site, value in given.items()
                                                 if isinstance(value, str) and isinstance(
                                                     stated.get(site), str)
                                                 and stated[site] != value), None)):
                raise MechanismError(
                    f"`{mol.name}` writes {other} {given[other]!r}, but its row writes "
                    f"{agent.name} with {other} {stated[other]!r}: a molecule of a scheme is its "
                    "row's agent, in the states the row writes it in. Write the role of a row "
                    "that takes it so"
                )
            if unknown := sorted(set(given) - set(monomer.sites)):
                none = "no row of its binding writes" if len(over) > 1 else "its row does not write"
                raise MechanismError(
                    f"`{mol.name}` writes `{'`, `'.join(unknown)}`, which {none} of "
                    f"{agent.name}: leave it out; "
                    + _sites_text(agent.name, monomer.sites, monomer.site_states))
            for site, value in given.items():
                state = value[0] if isinstance(value, tuple) else value
                if made and (value is ANY or value is WILD or site in monomer.site_states
                             and not isinstance(state, str)):
                    raise MechanismError(
                        f"`{mol.name}` makes {agent.name} new with its {site} left open: write it "
                        "as it is made, "
                        + _sites_text(agent.name, monomer.sites, monomer.site_states))
                if isinstance(state, str) and state not in monomer.site_states.get(site, ()):
                    raise MechanismError(
                        f"`{mol.name}` names a state {state!r} {agent.name}'s site {site!r} does "
                        f"not take; {_sites_text(agent.name, monomer.sites, monomer.site_states)}")
            mps += [monomer(**(stated | given)), *mine[1:]]
        out.append(pysb.ComplexPattern(mps, None))
    return out


def _notation_agent(text: str, over: tuple[Statement, ...]) -> Agent:
    from . import notation

    try:
        return Agent._from_json(notation.parse_agent(
            text, {name: a.db_refs for name, a in _by_name(*over).items()}))
    except notation.NotationError as exc:
        raise MechanismError(f"amount({text}): {exc}") from None


def _rate_value(over, model, rate: _Rate, params, agents, name, amounts):
    """``rate`` as the value of a rule, ``name`` if an expression, each amount it reads an
    observable, recorded in ``amounts`` (its name -> the amount as written)."""
    from indra.assemblers.pysb.assembler import get_monomer_pattern

    from .mechanisms import _RATE_FUNCTIONS, _add
    from .mechanisms import over as read_over

    if rate.text in params:
        return params[rate.text]
    observables = {}
    text = rate.text
    for k, written in enumerate(rate.agents):
        obs = pysb.Observable(
            f"{name}_agent{k}",
            get_monomer_pattern(model, _notation_agent(written, over)),
            _export=False,
        )
        _add(model, obs)
        observables[f"__agent{k}"] = obs
        amounts[obs.name] = written
    for k, pattern in enumerate(rate.amounts):
        (cp,) = _pattern_side(over, model, (tuple(_molecule(n) for n in _complex_nodes(pattern)),),
                              agents, fresh=None)
        obs = pysb.Observable(f"{name}_amount{k}", cp, _export=False)
        _add(model, obs)
        observables[f"__amount{k}"] = obs
        amounts[obs.name] = pattern
        text = text.replace(f"amount({pattern})", f"__amount{k}", 1)
    read = {**{p: params[p] for p in rate.names}, **observables, "time": time}
    expr = read_over(sympy.sympify(
        text.replace("^", "**"),
        locals={**{n: sympy.Symbol(n) for n in read}, **_RATE_FUNCTIONS},
    ), read)
    expression = pysb.Expression(name, expr, _export=False)
    _add(model, expression)
    return expression


# ------------------------------------------------------------------------------- describing
#: Statement types no row can use: bases of the concrete types, and Influence, over concepts.
ABSTRACT = frozenset(
    {"AddModification", "RemoveModification", "Modification", "SelfModification",
     "RegulateActivity", "Association", "Influence"}
)
#: What a placeholder of these types takes besides its agents.
_EXTRA = {
    "Translocation": {"from_location": "cytoplasm", "to_location": "nucleus"},
    "ActiveForm": {"activity": "activity", "is_active": True},
}


def placeholder(stmt_type: str, enzyme: bool = True) -> Statement:
    """A statement of ``stmt_type`` whose agents are named by role: what :func:`describe` builds.
    Without ``enzyme``, a modification names none."""
    if stmt_type in ABSTRACT:
        raise MechanismError(f"{stmt_type} is no statement a row can use")
    if JOIN in stmt_type:
        raise MechanismError(f"{stmt_type} is built over the rows one binding joins")
    cls = get_statement_by_name(stmt_type)
    args = dict(_EXTRA.get(stmt_type, {}))
    for role in cls._agent_order:
        if role == "enz" and not enzyme:
            args[role] = None
        elif role == "members":
            args[role] = [Agent("members_0"), Agent("members_1")]
        elif role in ("obj_from", "obj_to"):
            args[role] = [Agent(role)]
        elif role == "enz" and stmt_type == "Transphosphorylation":
            # The substrate is the enzyme's bound partner, a molecule of the same kind.
            args[role] = Agent(role, bound_conditions=[BoundCondition(Agent(role))])
        elif role == "agent" and stmt_type == "ActiveForm":
            args[role] = Agent(role, activity=None)
        else:
            args[role] = Agent(role)
    try:
        return cls(**args)
    except TypeError as exc:
        raise MechanismError(f"{stmt_type} takes more than its agents ({exc}); build it to see") from None


def rate_parameters(scheme: str) -> list[str]:
    """The parameters ``scheme``'s rates name: what its definition declares."""
    return sorted({n for line in parse(scheme) for r in line.rates for n in _rate(r).names})


def describe(stmt_type: str, policy: str, library) -> str:
    """The entry ``(stmt_type, policy)`` of ``library`` as a scheme: built for
    :func:`placeholder`'s statement and read back."""
    stmt, model, emission = _on_placeholder(stmt_type, policy, library)
    agents = role_agents(stmt)
    lines = [_describe_rule(stmt, model.rules[name], agents) for name in emission.rules]
    if not lines:
        raise MechanismError(f"{(stmt_type, policy)} builds no rule for a placeholder statement")
    return "\n".join(lines)


def _on_placeholder(stmt_type: str, policy: str, library):
    """The entry ``(stmt_type, policy)`` of ``library`` built for :func:`placeholder`'s statement:
    the statement, the model and the emission."""
    from .mechanisms import Binding, assemble

    stmt = placeholder(stmt_type)
    try:
        model, (emission,) = assemble([Binding("r", (stmt,), policy)], {}, library)
    except MechanismError as exc:
        if getattr(stmt, "enz", None) is None:
            raise
        # An entry with no place for an enzyme refuses one: `basal`, and what is written on it.
        # Any other refusal is the one to report.
        stmt = placeholder(stmt_type, enzyme=False)
        try:
            model, (emission,) = assemble([Binding("r", (stmt,), policy)], {}, library)
        except MechanismError:
            raise exc from None
    return stmt, model, emission


def _describe_rule(stmt, rule, agents) -> str:
    expr = rule.rule_expression

    def side(rp: ReactionPattern) -> str:
        cps = [cp for cp in rp.complex_patterns if cp is not None]
        return " + ".join(" % ".join(_describe_mp(stmt, mp, agents) for mp in cp.monomer_patterns)
                          for cp in cps) or "None"

    rates = [rule.rate_forward] + ([rule.rate_reverse] if rule.is_reversible else [])
    text = f"{side(expr.reactant_pattern)} {'|' if rule.is_reversible else '>>'} {side(expr.product_pattern)}"
    text += " @ " + ", ".join(_describe_rate(stmt, r, agents) for r in rates)
    return text + (" delete_molecules" if rule.delete_molecules else "")


def _site_back(stmt, role: str, site: str, agents) -> str:
    """A site of ``role``'s monomer as the scheme names it (:func:`_site_name` inverted)."""
    if isinstance(stmt, Modification) and site == get_mod_site_name(stmt._get_mod_condition()):
        return MOD
    if role in agents and site == _activity_site(stmt, role):
        return ACT
    for name, agent in agents.items():
        if site == get_binding_site_name(agent):
            return name
    return site


def _value_back(stmt, site_token: str, value) -> str:
    if isinstance(value, tuple):
        return f"({_value_back(stmt, site_token, value[0])}, {_value_back(stmt, site_token, value[1])})"
    if value is None:
        return "None"
    if value is ANY:
        return "ANY"
    if value is WILD:
        return "WILD"
    if site_token == MOD and isinstance(value, str):
        return repr(_OFF_ON[_mod_states(stmt).index(value)])
    return repr(value)


def _describe_mp(stmt, mp, agents) -> str:
    name = next((r for r, a in agents.items() if _n(a.name) == mp.monomer.name), mp.monomer.name)
    sites = []
    for site, value in mp.site_conditions.items():
        token = _site_back(stmt, name, site, agents)
        sites.append(f"{token}={_value_back(stmt, token, value)}")
    return f"{name}({', '.join(sites)})"


def _describe_rate(stmt, rate, agents) -> str:
    if isinstance(rate, pysb.Parameter):
        return rate.name.split("_", 1)[1] if "_" in rate.name else rate.name
    subs = {}
    for symbol in rate.expr.free_symbols:
        if isinstance(symbol, pysb.Parameter):
            subs[symbol] = sympy.Symbol(symbol.name.split("_", 1)[1])
        elif isinstance(symbol, pysb.Observable):
            (cp,) = symbol.reaction_pattern.complex_patterns
            pattern = " % ".join(_describe_mp(stmt, mp, agents) for mp in cp.monomer_patterns)
            subs[symbol] = sympy.Symbol(f"amount({pattern})")
        elif isinstance(symbol, pysb.Expression):
            subs[symbol] = sympy.Symbol(_describe_rate(stmt, symbol, agents))
    return str(rate.expr.xreplace(subs).replace(sympy.Piecewise, lambda *pairs: sympy.Function(
        "piecewise")(*(x for pair in pairs for x in pair if x is not sympy.true))))
