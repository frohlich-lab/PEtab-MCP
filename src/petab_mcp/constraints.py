"""Causal constraints: claims the model must make, given when the session starts (PEtab-MCP#134).

A constraint is a ``statements`` row without a binding:

    c1: EPO phosphorylates EpoR_JAK2 at Y1007          # [curated] Bachmann et al. 2011
    c2: EPO increases SOCS3
    c3: STAT5 does not affect EPO
    a1: STAT5{pY694} is active
    c4: EPO activates STAT5

Each is read, once, into what it asks (:class:`Constraint`): that its subject, raised, move a form
of an agent one way, traced from the subject through the network the rows expand to
(:mod:`tracing`). The subject is the statement's catalyst, or the enzyme of a self-modification (a
statement with neither, a binding, names no cause to trace); the form is what its reaction makes (a
phosphorylation's phosphorylated substrate), or what a removal takes away. ``X does not affect Y``
holds where the trace moves no form of Y from X. ``<agent> is active`` (``inactive``, ``as
kinase``) declares the forms ``activates`` and ``inhibits`` are about: activity is what the user
says, never inferred from the agent's rows, and an activity constraint on an undeclared agent is
refused as the file loads. A regulator of a reaction a declared active form catalyses moves that
activity ("IBMX inhibits PDE").

A regulator hands a change on as the kind its rate records (:attr:`mechanisms.Emission.derived`,
signed on the version's bounds by :func:`regulation.resign`). One its rate cannot sign
(``modulated_by``) hands on no direction, so it carries no signed constraint, but it is an effect,
so it breaks ``does not affect``.

An amount is read as a readout reads it: the sum over the species holding an agent in the stated
form, the total where none is stated, and only a net change counts. A row that moves an agent
between forms inside the set it names changes nothing (``EGF binds EGFR`` leaves total EGFR as it
is).

Constraints were first checked on chains of the rows' claims, read by hand from each statement
(#134's prototype and #136's first version). Each special case it needed (a binding's complex
coming apart, a link into a complex needing more of the complex itself, a step through the same row
twice, sequestration at any step) was a hand-written reading of mechanics that BioNetGen's matching
already decides, so tracing replaced it: on the formulations #134 measured it holds every true
claim, the one the chains refused included (PRKACA raising cAMP), and one false claim fewer. The
three false claims it holds each have a route of its sign beside the one that wins in simulation
(bachmann's SHP1 and SOCS3 feedbacks, boehm's STAT5A coming back from the heterodimer). Whether a
model moves its object one way or the other is not decidable from its structure once it has
feedback (on those formulations a route of the opposite sign exists for most true claims), so a
constraint holds wherever the trace moves it as claimed, whatever else the trace also finds; which
way the fitted model moves it is the fit's to say. There is no signed negative (``not X increases
Y``) for the same reason: feedback breaks it on true models, and the way out would be deleting true
feedback.

Agents are matched by NAME, the model's identity: two agents may share a grounding (bachmann's
SOCS3 and SOCS3_oe, a gene's nRNA, mRNA and protein), so INDRA's comparisons run on copies keyed
by name (:func:`statements.named`, PEtab-MCP#137). A check runs BioNetGen on the model the rows
build, once to expand it and once per subject it traces (seconds to a minute on the formulations
measured). A constraint's statement is read by :func:`notation.statement`, the row reader's own;
``does not affect`` and ``is active`` are this module's.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from .errors import ValidationError

_LINE = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*)", re.S)
_ACTIVE = re.compile(r"(.+?)\s+is\s+(active|inactive)(?:\s+as\s+([A-Za-z_]+))?")
_UNAFFECTED = re.compile(r"(.+?)\s+does\s+not\s+affect\s+(.+)")


class ConstraintError(ValidationError):
    """A constraint the server cannot read or check, with which one and why."""


class _Form(NamedTuple):
    """A form of an agent a constraint is about, the way its subject must move it (``None``: any
    way), and whether it is a declared active form, whose activity a regulator of a reaction it
    catalyses moves."""

    agent: Any
    way: int | None
    active: bool = False


@dataclass
class Constraint:
    """A constraint as written (``text``, without its id) and what it asks: that ``subject``,
    raised, move any of ``forms`` the way it says, traced through the network the rows expand to
    (:mod:`tracing`)."""

    id: str
    text: str
    subject: Any
    forms: list[_Form]
    source: str | None = None


@dataclass
class ActiveForm:
    """A form of an agent the user declares active (or inactive) as an activity: INDRA's own
    ``ActiveForm`` statement (``statement``), so what reads the constraints (INDRA's assemblers,
    a signed graph, gemot's analysis) gets the declaration as INDRA states it."""

    id: str
    text: str
    statement: Any
    source: str | None = None

    @property
    def agent(self):
        return self.statement.agent

    @property
    def activity(self) -> str:
        return self.statement.activity

    @property
    def active(self) -> bool:
        return self.statement.is_active


@dataclass
class Constraints:
    """A session's constraints and the active forms they read."""

    items: tuple[Constraint, ...]
    active_forms: tuple[ActiveForm, ...] = ()

    def texts(self) -> list[str]:
        """Every constraint and active form as a line of the notation, id first."""
        return [f"{x.id}: {x.text}" for x in (*self.active_forms, *self.items)]


# --------------------------------------------------------------------------------------- read
def read(path: str | Path, groundings: dict[str, dict] | None = None) -> Constraints:
    """The constraints in the file at ``path``, one per line (:func:`parse`); a line that starts
    with ``#`` is a comment, and ``#`` after a constraint gives its source."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return parse([s for s in lines if s.strip() and not s.lstrip().startswith("#")], groundings)


def parse(lines: list[str], groundings: dict[str, dict] | None = None) -> Constraints:
    """``lines`` as constraints, grounded as the rows are by the entity map's names. Raises
    :class:`ConstraintError` naming each that does not read or that the server could not check."""
    from . import notation

    groundings = groundings or {}
    forms, read_later, problems = [], [], []
    for line in lines:
        m = _LINE.fullmatch(line)
        if not m:
            problems.append(f"a constraint starts with its id and ':': {line!r}")
            continue
        cid, (body, source) = m.group(1), notation._split_comment(m.group(2))
        body = body.strip()
        if active := _ACTIVE.fullmatch(body):
            try:
                forms.append(_active_form(cid, body, active, source, groundings))
            except (ConstraintError, notation.NotationError) as exc:
                problems.append(f"{cid!r}: {exc}")
        else:
            read_later.append((cid, body, source))
    items = []
    for cid, body, source in read_later:  # after every active form, which they may read
        try:
            items.append(_constraint(cid, body, source, forms, groundings))
        except (ConstraintError, notation.NotationError) as exc:
            problems.append(f"{cid!r}: {exc}")
    ids = [x.id for x in (*forms, *items)]
    problems += [f"id {i!r} is given twice" for i in sorted({i for i in ids if ids.count(i) > 1})]
    if problems:
        raise ConstraintError("the constraints do not read: " + "; ".join(problems))
    return Constraints(tuple(items), tuple(forms))


def _active_form(cid, body, m, source, groundings) -> ActiveForm:
    from . import notation

    activity = m.group(3) or "activity"
    if activity not in notation.activity_types:
        raise ConstraintError(
            f"no activity {activity!r}; one of {', '.join(sorted(notation.activity_types))}"
        )
    from indra.statements import ActiveForm as Declared

    agent = _agent(notation.parse_agent(m.group(1), groundings))
    return ActiveForm(cid, body, Declared(agent, activity, m.group(2) == "active"), source)


def _constraint(cid, body, source, active_forms, groundings) -> Constraint:
    from indra.statements import RegulateActivity, RemoveModification

    from . import notation
    from .statements import problems

    if body.startswith("not "):
        raise ConstraintError(
            "there is no `not ...`. In a model with feedback the network usually moves it each "
            "way, so it would refuse true models; write `X does not affect Y` (no traced change "
            "either way)"
        )
    if pair := _UNAFFECTED.fullmatch(body):
        subject, obj = (_agent(notation.parse_agent(a, groundings)) for a in pair.groups())
        return Constraint(cid, body, subject, [_Form(obj, None)], source)
    st = statement_json(body, groundings)
    if unread := problems(st):
        raise ConstraintError("; ".join(unread))
    stmt = _stmt(st)
    if stmt is None:
        raise ConstraintError("not a statement INDRA can read")
    subject = _subject(stmt)
    if subject is None:
        raise ConstraintError(
            f"a {type(stmt).__name__} names no cause and effect to trace; write the cause and the "
            "effect it is about (`X increases Y`)"
        )
    if isinstance(stmt, RegulateActivity):
        way = 1 if stmt.is_activation else -1
        forms = [
            _Form(f.agent, way if f.active else -way, f.active)
            for f in active_forms
            if _name(f.agent.name) == _name(stmt.obj.name)
            and stmt.obj_activity in ("activity", f.activity)
            and compatible(f.agent, stmt.obj)
        ]
        if not forms:
            raise ConstraintError(
                f"is about the activity of {stmt.obj.name}, and no line declares which form of it "
                f"is active: declare one (`a1: {stmt.obj.name}{{pS10}} is active`), or name the "
                f"form the constraint is about (`... increases {stmt.obj.name}{{pS10}}`)"
            )
        return Constraint(cid, body, subject, forms, source)
    reactants, products = _reaction(stmt)
    forms = [*(_Form(p, way) for p, way in products), *(_Form(r, -1) for r in reactants)]
    if isinstance(stmt, RemoveModification):  # about the modified form it takes away
        forms.reverse()
    return Constraint(cid, body, subject, forms[:1], source)


def statement_json(text: str, groundings: dict[str, dict] | None = None) -> dict:
    """A statement in the notation (:func:`notation.statement`) as INDRA's JSON. Raises
    :class:`notation.NotationError`."""
    from . import notation

    r = notation._Reader(text, groundings or {})
    st = notation.statement(r)
    rest = r.text[r.pos:]
    if re.fullmatch(r"\s*,\s*(?:in)?directly\s*", rest):
        r.fail("a constraint takes no `, directly` or `, indirectly`: every one is traced; drop it")
    if re.match(r"\s*,\s*(?:activated|inhibited|modulated) by\b", rest):
        r.fail("a constraint states no regulator: the network the rows expand to carries it")
    if not r.done():
        r.fail("unexpected text")
    return st


# ------------------------------------------------------------------------------------- agents
def _name(name: str) -> str:
    from indra.assemblers.pysb.assembler import _n

    return _n(name)


def _agent(data: dict):
    from indra.statements import Agent

    return Agent._from_json(deepcopy(data))


def _stmt(statement: dict):
    from indra.statements import stmts_from_json

    from .statements import with_defaults

    got = stmts_from_json([with_defaults(statement)])
    return got[0] if got else None


def _text(agent) -> str:
    from . import notation

    try:
        return notation.agent_text(agent.to_json())
    except (ValueError, KeyError):
        return agent.name


def compatible(a, b) -> bool:
    """Whether one form of one agent can be both ``a`` and ``b``: the same name, and no condition of
    one contradicts the other's."""
    if _name(a.name) != _name(b.name):
        return False
    if any(
        (m.mod_type, m.residue, m.position, not m.is_modified)
        == (n.mod_type, n.residue, n.position, n.is_modified)
        for m in a.mods
        for n in b.mods
    ):
        return False
    if any(
        _name(x.agent.name) == _name(y.agent.name) and x.is_bound != y.is_bound
        for x in a.bound_conditions
        for y in b.bound_conditions
    ):
        return False
    if a.location and b.location and a.location != b.location:
        return False
    return not (
        a.activity
        and b.activity
        and a.activity.activity_type == b.activity.activity_type
        and a.activity.is_active != b.activity.is_active
    )


def refines(a, b) -> bool:
    """Whether ``a`` is ``b`` or a form of it: every condition ``b`` writes, ``a`` writes too (a
    residue or position ``b`` leaves out, any). INDRA's ``Agent.refinement_of`` on copies keyed by
    name (:func:`statements.named`), since INDRA keys an agent on its grounding, with types the same
    or not (:class:`_Types`). A location is the model's compartment, the same or not: INDRA's GO
    ``part of`` would make a form in the cytosol one in the cytoplasm."""
    from .statements import named

    if b.location and a.location != b.location:
        return False
    a, b = _placeless(named(a)), _placeless(named(b))
    return a.refinement_of(b, _Types())


class _Types:
    """The ontology :func:`refines` hands INDRA: a modification or activity type is itself and no
    other, and no agent is another (INDRA's would load its whole bio-ontology to say so)."""

    def isa(self, *_) -> bool:
        return False

    isa_or_partof = isa


def _placeless(agent):
    agent.location = None
    for condition in agent.bound_conditions:
        _placeless(condition.agent)
    return agent


def _reaction(stmt) -> tuple[list, list]:
    """What ``stmt`` takes and what it makes, each with ``1`` or ``-1``: :func:`statements._reaction`,
    a removal taking what it removes once (its product's -1), and a binding as its complex, each
    member bound to the others, made from each member free of them (as written, a member names no
    partner, so it read as possibly bound already; its own written condition on a partner gives
    way to the binding's)."""
    from indra.statements import BoundCondition, Complex

    from .statements import _reaction as reaction
    from .statements import name_key

    if isinstance(stmt, Complex):
        whole, free = [], []
        for a in stmt.members:
            others = [b for b in stmt.members if b is not a]
            kept = [
                bc
                for bc in a.bound_conditions
                if _name(bc.agent.name) not in {_name(b.name) for b in others}
            ]
            w, f = deepcopy(a), deepcopy(a)
            w.bound_conditions = [*kept, *(BoundCondition(b) for b in others)]
            f.bound_conditions = [*kept, *(BoundCondition(b, False) for b in others)]
            whole.append((w, 1))
            free.append(f)
        return free, whole
    reactants, made = reaction(stmt)
    removed = {name_key(p) for p, _ in made}
    return [r for r in reactants if name_key(r) not in removed], made


def _subject(stmt):
    """What first drives ``stmt`` (:func:`_subjects`); ``None``."""
    return next(iter(_subjects(stmt)), None)


def _subjects(stmt) -> list:
    """What drives ``stmt``: its catalyst, or the enzyme of a self-modification, and all that a
    conversion gives back as it took it (K of ``S + K -> P + K``, A of ``S + A -> A + A``)."""
    from indra.statements import Conversion, SelfModification

    from .statements import _catalyst, name_key

    if isinstance(stmt, SelfModification):
        return [stmt.enz]
    subjects = [] if (subject := _catalyst(stmt)[0]) is None else [subject]
    if isinstance(stmt, Conversion):
        taken, made = ([name_key(x) for x in side] for side in (stmt.obj_from, stmt.obj_to))
        subjects += [x for x, key in zip(stmt.obj_from, taken)
                     if taken.count(key) <= made.count(key)]
    return subjects


# ------------------------------------------------------------------------------------- changes
@dataclass
class _Step:
    """What one row's reaction changes, each ``(agent, change)``."""

    prefix: str
    effects: list[tuple[Any, int]]


def steps(record: dict | None) -> list[_Step]:
    """What the reaction of each of ``record``'s rows (a statements record) changes: a joint
    binding's, the one reaction its scheme writes (:attr:`mechanisms.Emission.reaction`)."""
    from .statements import Composed, written_last

    out = []
    for row in (record or {}).get("rows", []):
        stmt = _stmt(row["statement"])
        if stmt is None or not written_last(row):
            continue
        if composed := (row.get("emission") or {}).get("reaction"):
            stmt = Composed.from_json(composed)
        reactants, products = _reaction(stmt)
        out.append(_Step(row["prefix"], [*products, *((r, -1) for r in reactants)]))
    return out


def _moved(step: _Step, form: _Form) -> bool:
    """Whether ``step`` changes ``form``: any form of its agent, for a form any change of which
    counts (``does not affect``); else by the net over the forms within it, or over those that may
    be partly within it (a product whose location the row leaves to the model's default, read by a
    row that names one), each netted on its own: a binding that moves EGFR from free to bound
    leaves EGFR{pY1068} as it is."""
    if form.way is None:
        return any(compatible(e, form.agent) for e, _ in step.effects)
    within = sum(c for e, c in step.effects if refines(e, form.agent))
    partly = sum(
        c for e, c in step.effects if not refines(e, form.agent) and compatible(e, form.agent)
    )
    return bool(within or partly)


# --------------------------------------------------------------------------------------- check
@dataclass
class Verdict:
    """Whether a constraint holds, and on what: the rows whose reactions move its form, traced
    from its subject; or why it does not; or, held, why it could not be checked."""

    ok: bool
    rows: tuple[str, ...] = ()
    why: str | None = None
    unchecked: str | None = None

    def stored(self) -> dict[str, Any]:
        return {
            k: list(v) if k == "rows" else v for k, v in self.__dict__.items() if v or k == "ok"
        }

    @classmethod
    def restored(cls, data: dict[str, Any]) -> Verdict:
        """A verdict as :meth:`stored` kept it."""
        return cls(data["ok"], tuple(data.get("rows") or ()), data.get("why"), data.get("unchecked"))


def check(
    constraints: Constraints, record: dict | None, model: Callable[[], tuple] | None = None
) -> dict[str, Verdict]:
    """Each constraint's :class:`Verdict` on the model ``record`` (a statements record, ``None``
    for a model not built from statements, which claims nothing), one trace per subject
    (:mod:`tracing`): a model whose rows move none of a constraint's forms from its subject, or
    not as claimed, breaks it. ``model`` builds the PySB model the record's rows build, seeded,
    and its emissions (:func:`operations.statements_model`), built only where there is a
    constraint to trace. One whose network holds no species of a constraint's subject, or of any
    of its forms, is not traced for it (:func:`_missing`). A trace that fails is no reason to
    refuse a model: it holds, unchecked, and says why."""
    import logging

    from . import tracing
    from .statements import bound_by, written_last

    items = constraints.items
    if not items or not (record or {}).get("rows"):
        return {c.id: Verdict(c.forms[0].way is None, why=None if c.forms[0].way is None else
                              "no row claims anything") for c in items}
    try:
        built, emissions = model()
        tracing._expand(built)
    except Exception as exc:  # noqa: BLE001 - a check that breaks refuses nothing; never a crash
        logging.getLogger(__name__).exception("building the model to trace constraints on failed")
        return {c.id: Verdict(True, unchecked=f"its model could not be built to trace: {exc}")
                for c in items}
    derived = {bound_by(row): (row.get("emission") or {}).get("derived") or {}
               for row in record["rows"] if written_last(row)}
    reactions = steps(record)
    groups: dict[tuple[str, bool], list[Constraint]] = {}
    for c in items:
        groups.setdefault((_text(c.subject), c.forms[0].way is None), []).append(c)
    out = {}
    for (subject_text, unsigned), cs in groups.items():
        subject = cs[0].subject
        missing = {c.id: why for c in cs if (why := _missing(built, c, reactions))}
        # Nothing moves what no species holds: `does not affect` holds, a signed claim breaks.
        out |= {
            cid: Verdict(unsigned, why=None if unsigned else why) for cid, why in missing.items()
        }
        cs = [c for c in cs if c.id not in missing]
        if not cs:
            continue
        targets = {
            (c.id, i): (f.agent, f.active, f.way is None)
            for c in cs
            for i, f in enumerate(c.forms)
            if _held(built, f.agent)
        }
        try:
            found = tracing.trace(built, emissions, derived, subject, targets, unsigned=unsigned)
        except Exception as exc:  # noqa: BLE001 - BioNetGen refusing refuses nothing
            logging.getLogger(__name__).exception("tracing %s failed", subject_text)
            out |= {c.id: Verdict(True, unchecked=f"tracing {subject_text} failed: {exc}")
                    for c in cs}
            continue
        for c in cs:
            out[c.id] = _read_trace(c, found.moved, found.reached, reactions)
    return out


def _held(model, agent) -> bool:
    """Whether a species of ``model``'s expanded network is within the form ``agent`` writes."""
    import pysb
    from pysb.pattern import match_complex_pattern

    from .mechanisms import agent_pattern

    try:
        pattern = pysb.ComplexPattern(agent_pattern(model, agent), None)
    except Exception:  # noqa: BLE001 - a form the rows never write is formed nowhere
        return False
    return any(match_complex_pattern(pattern, sp) for sp in model.species)


def _missing(model, c: Constraint, reactions: list[_Step]) -> str | None:
    """What ``c`` needs that no species of ``model``'s expanded network holds, and what adds it:
    its subject, or every one of its forms; ``None`` where the network holds both."""
    if not _held(model, c.subject):
        return _absent(model, c.subject, "; the constraint traces from it")
    if any(_held(model, f.agent) for f in c.forms):
        return None
    form = c.forms[0]
    changers = sorted({s.prefix for s in reactions if _moved(s, form)})
    return _absent(model, form.agent, "", changers)


def _absent(model, agent, role: str, changers: tuple[str, ...] | list[str] = ()) -> str:
    """That ``model`` holds no species of ``agent`` (``role``: what the constraint does with it),
    and what adds one: a seed of a mutant, which no row makes (``changers``, the rows that change
    a form of it, then reach it); a row naming an agent the model lacks; else a row forming it."""
    from indra.statements import Agent

    name = _name(agent.name)
    mutant = Agent(agent.name, mutations=agent.mutations)
    if agent.mutations and not _held(model, mutant):
        seed = "_".join([name, *(
            "".join(str(p) for p in (m.residue_from, m.position, m.residue_to) if p)
            for m in agent.mutations
        )])
        return (
            f"the model has no species {_text(agent)}; nothing seeds or forms it{role}. A seed "
            f'`{{"name": "{seed}", "agent": "{_text(mutant)}", "amount": ...}}` adds one'
            + (f", and `{'`, `'.join(changers)}` would then reach it" if changers else "")
        )
    if name not in model.monomers.keys():
        return (
            f"the model has no {agent.name}{role}. Agents match by name: a row or a seed that "
            f"names {agent.name} adds it"
        )
    return (
        f"the model has no species {_text(agent)}; nothing seeds or forms it{role}. A row that "
        "forms it adds one"
    )


def _read_trace(c: Constraint, moved: dict, reached: list[str], reactions: list[_Step]) -> Verdict:
    """``c``'s verdict on what tracing its subject moved: any of its forms the way it claims (any
    way, for ``does not affect``, which holds where none moves)."""
    from .tracing import Moved

    found = [(f, moved.get((c.id, i)) or Moved()) for i, f in enumerate(c.forms)]
    subject = _text(c.subject)
    if c.forms[0].way is None:
        hit = [(f, m) for f, m in found if m.raised or m.lowered]
        if not hit:
            return Verdict(True)
        rows = tuple(dict.fromkeys(r for _, m in hit for r in (*m.rows[1], *m.rows[-1])))
        return Verdict(False, rows, why=f"tracing {subject} moves {_text(hit[0][0].agent)}"
                       + (f" through rows `{'`, `'.join(rows)}`" if rows else ""))
    for f, m in found:
        if (m.raised if f.way > 0 else m.lowered):
            return Verdict(True, tuple(m.rows[f.way]))
    form = c.forms[0]
    what = _text(form.agent) if not form.active else f"the activity of {form.agent.name}"
    way = "raises" if form.way > 0 else "lowers"
    changers = sorted({s.prefix for s in reactions if _moved(s, form)})
    traced = [name for name in reached if name != _name(c.subject.name)]
    return Verdict(False, why=(
        f"tracing {subject} through the network its rows expand to never {way} {what}; "
        + (f"it reaches {', '.join(traced[:8])}" + (" ..." if len(traced) > 8 else "")
           if traced else "it reaches no other agent")
        + (f"; the rows that change {what} are `{'`, `'.join(changers[:8])}`" if changers else "")
    ))


# ------------------------------------------------------------------------------------ commit
def enforce(
    constraints: Constraints, record: dict | None, model: Callable[[], tuple] | None = None
) -> tuple[dict, str | None]:
    """Check ``record`` (the statements record a change would commit, ``model`` building its
    model, :func:`check`) against ``constraints``. Raises :class:`operations.OperationError`
    (cause ``constraint_violated``) naming each it breaks. Returns what the record keeps (the
    constraints as checked and each verdict), and a warning naming each that could not be
    checked, or ``None``."""
    verdicts = check(constraints, record, model)
    broken = [c for c in constraints.items if not verdicts[c.id].ok]
    if broken:
        from .operations import OperationError

        detail = "; ".join(f"`{c.id}` ({c.text}): {verdicts[c.id].why}" for c in broken)
        unbuilt = (
            ""
            if record
            else (
                "This model was not built from statements, and a model claims "
                "only what its rows state. "
            )
        )
        raise OperationError(
            f"make_changes: the model breaks {len(broken)} of the session's constraints: {detail}. "
            f"{unbuilt}NOTHING was applied.",
            cause="constraint_violated",
        )
    said = "; ".join(
        f"`{c.id}` ({c.text}) was not checked: {verdicts[c.id].unchecked}"
        for c in constraints.items
        if verdicts[c.id].unchecked
    )
    kept = {
        "checked": constraints.texts(),
        "verdicts": {cid: v.stored() for cid, v in verdicts.items()},
    }
    return kept, said or None


# -------------------------------------------------------------------------------------- update
def change(old: Constraints | None, new: Constraints) -> str:
    """How ``new`` differs from ``old``: ``same``, ``looser`` (each new constraint is an old one),
    ``tighter`` (each old one a new one) or ``both``. A change of the declared active forms changes
    what every activity constraint means, so it is ``both``."""
    old = old or Constraints(())
    if [f.text for f in old.active_forms] != [f.text for f in new.active_forms]:
        return "both"
    was, now = {c.text for c in old.items}, {c.text for c in new.items}
    looser, tighter = now <= was, was <= now
    return (
        "same" if looser and tighter else "looser" if looser else "tighter" if tighter else "both"
    )


def kept(constraints: Constraints, record: dict | None) -> dict[str, Verdict]:
    """The verdicts ``record`` keeps from its commit for those of ``constraints`` it was checked
    under, by id: the same text, under the same declared active forms."""
    checked = (record or {}).get("constraints") or {}
    stored = checked.get("verdicts") or {}
    said = dict(line.partition(": ")[::2] for line in checked.get("checked") or [])
    forms = sorted(text for cid, text in said.items() if cid not in stored)
    if forms != sorted(f.text for f in constraints.active_forms):
        return {}
    by_text = {said[cid]: Verdict.restored(v) for cid, v in stored.items() if cid in said}
    return {c.id: by_text[c.text] for c in constraints.items if c.text in by_text}
