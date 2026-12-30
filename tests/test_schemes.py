"""Schemes: a mechanism as PySB rules over a statement's roles (:mod:`petab_mcp.schemes`).

The notation both reads the library and writes into it, so the two must invert each other: an
entry's description, compiled as a written mechanism, builds the entry's own rules. Checked for
every entry on its placeholder statement, and for a spread of entries on statements of real
agents, where sites are named after the partners and the statement's own residue.

What it does NOT promise: a row agent's own written states (``AKT1{pS473}``) apply to every
occurrence of it in a scheme, where INDRA's entries apply them to some rules and not others (its
enzyme-substrate release ignores them).
"""

from __future__ import annotations

import re
from copy import deepcopy

import pysb
import pytest
import sympy
from indra.statements import (
    Activation,
    ActivityCondition,
    Agent,
    Autophosphorylation,
    BoundCondition,
    Complex,
    Conversion,
    DecreaseAmount,
    Dephosphorylation,
    IncreaseAmount,
    Inhibition,
    ModCondition,
    Phosphorylation,
)
from laws import assemble, scheme_for

from petab_mcp import mechanisms as M
from petab_mcp import schemes as S
from petab_mcp.errors import MechanismError
from petab_mcp.statements import PopulationTransition


def _canon(model, emission):
    """The rules an emission built, comparable across models: each side's complexes as sets of
    molecules with their site conditions, an explicit `None` complex dropped (PySB builds the same
    reaction either way)."""

    def side(rp):
        return sorted(
            tuple(
                sorted(
                    (mp.monomer.name, tuple(sorted((k, str(v)) for k, v in mp.site_conditions.items())))
                    for mp in cp.monomer_patterns
                )
            )
            for cp in rp.complex_patterns
            if cp is not None
        )

    out = []
    for name in emission.rules:
        rule = model.rules[name]
        rates = [rule.rate_forward] + ([rule.rate_reverse] if rule.is_reversible else [])
        out.append(
            (
                side(rule.rule_expression.reactant_pattern),
                side(rule.rule_expression.product_pattern),
                rule.is_reversible,
                rule.delete_molecules,
                tuple(type(r).__name__ for r in rates),
            )
        )
    return sorted(out)


def _round_trip(make, stmt_type, policy):
    text = S.describe(stmt_type, policy, M.REGISTRY)
    library = dict(M.REGISTRY)
    library[(stmt_type, "written")] = M.written(
        {"statement_type": stmt_type, "policy": "written", "scheme": text,
         "parameters": S.rate_parameters(text)},
    )
    original, (e1,) = assemble([(make(), policy, "r")], {}, M.REGISTRY)
    compiled, (e2,) = assemble([(make(), "written", "r")], {}, library)
    return text, _canon(original, e1), _canon(compiled, e2)


_DESCRIBABLE = []
for _key in sorted(M.REGISTRY):
    try:
        S.describe(*_key, M.REGISTRY)
    except MechanismError:
        continue
    _DESCRIBABLE.append(_key)


def test_the_library_is_describable_but_for_abstract_types():
    undescribed = {k for k in M.REGISTRY if k not in _DESCRIBABLE}
    assert {t for t, _ in undescribed} <= S.ABSTRACT | {"ActiveForm"}  # ActiveForm builds no rule
    assert len(_DESCRIBABLE) > 150


@pytest.mark.parametrize("key", _DESCRIBABLE, ids=["/".join(k) for k in _DESCRIBABLE])
def test_every_entry_round_trips_on_its_placeholder(key):
    text, original, compiled = _round_trip(
        lambda: S.placeholder(key[0], enzyme=key[1] not in (M.BASAL, M.DISSOCIATIVE)), *key
    )
    assert compiled == original, text


_PHOSPHO = lambda: Phosphorylation(Agent("EGFR"), Agent("AKT1"), "S", "473")  # noqa: E731
_DEPHOSPHO = lambda: Dephosphorylation(Agent("PTEN"), Agent("AKT1"), "S", "473")  # noqa: E731
_REAL = [
    (_PHOSPHO, p)
    for p in ("indra_two_step", "indra_default", "indra_michaelis_menten", "processive",
              "indra_interactions_only")
] + [
    (_DEPHOSPHO, p) for p in ("indra_two_step", "indra_default")
] + [
    # `basal` and `dissociative` refuse a statement that names an enzyme.
    (lambda: Phosphorylation(None, Agent("AKT1"), "S", "473"), "basal"),
    (lambda: Dephosphorylation(None, Agent("AKT1"), "S", "473"), "basal"),
    (lambda: Dephosphorylation(None, Agent("AKT1"), "S", "473"), "dissociative"),
] + [
    (lambda: Complex([Agent("EGF"), Agent("EGFR")]), p)
    for p in ("indra_default", "stated", "assembly", "nondepleting")
] + [
    (lambda: Activation(Agent("RAF1"), Agent("MAP2K1")), p)
    for p in ("indra_default", "indra_michaelis_menten", "indra_interactions_only")
] + [
    (lambda: IncreaseAmount(Agent("TF"), Agent("GENE")), p)
    for p in ("indra_default", "mass_action", "indra_hill", "self_renewal")
] + [
    (lambda: Conversion(Agent("E"), [Agent("A")], [Agent("B")]), p)
    for p in ("mass_action", "release", "indra_default")
] + [
    (lambda: DecreaseAmount(Agent("MDM2"), Agent("TP53")), "indra_default")
]


@pytest.mark.parametrize("make, policy", _REAL, ids=[f"{m().__class__.__name__}/{p}" for m, p in _REAL])
def test_entries_round_trip_on_real_agents(make, policy):
    """Sites named after the partners (`akt1`, `egfr`) and the statement's residue (`S473`)."""
    text, original, compiled = _round_trip(make, type(make()).__name__, policy)
    assert compiled == original, text


def test_the_way_back_of_a_written_binding_takes_what_its_row_makes():
    """The row writes each partner free of the other, as only the forward rule takes them."""
    def free(name, other):
        return Agent(name, bound_conditions=[BoundCondition(Agent(other), False)])
    library = dict(M.REGISTRY)
    library["Complex", "mine"] = M.written(
        {"statement_type": "Complex", "policy": "mine", "parameters": ["kf", "kr"], "scheme":
         "members_0(members_1=None) + members_1(members_0=None) >> "
         "members_0(members_1=1) % members_1(members_0=1) @ kf\n"
         "members_0(members_1=1) % members_1(members_0=1) >> "
         "members_0(members_1=None) + members_1(members_0=None) @ kr"})
    _, (emission,) = assemble([(Complex([free("A", "B"), free("B", "A")]), "mine", "b")], {},
                                library)
    assert len(emission.rules) == 2


def test_two_step_reads_as_pysb():
    assert S.describe("Phosphorylation", "indra_two_step", M.REGISTRY).splitlines() == [
        "enz(sub=None) + sub(mod='off', enz=None) >> enz(sub=1) % sub(mod='off', enz=1) @ kf",
        "enz(sub=1) % sub(mod='off', enz=1) >> enz(sub=None) + sub(mod='on', enz=None) @ kc",
        "enz(sub=1) % sub(enz=1) >> enz(sub=None) + sub(enz=None) @ kr",
    ]


def test_a_scheme_writes_a_shape_no_entry_has():
    """An ordered two-site phosphorylation: the enzyme binds, sets S473, then T308 while still
    bound, then lets go. No library entry modifies two sites in one binding."""
    scheme = """
        enz(sub=None) + sub(enz=None, mod='off') | enz(sub=1) % sub(enz=1, mod='off') @ kf, kr
        enz(sub=1) % sub(enz=1, mod='off', T308='u') >> enz(sub=1) % sub(enz=1, mod='on', T308='u') @ kc1
        enz(sub=1) % sub(enz=1, mod='on', T308='u') >> enz(sub=None) + sub(enz=None, mod='on', T308='p') @ kc2
    """
    library = dict(M.REGISTRY)
    library[("Phosphorylation", "ordered")] = M.written(
        {"statement_type": "Phosphorylation", "policy": "ordered", "scheme": scheme,
         "parameters": ["kf", "kr", "kc1", "kc2"]},
    )
    model, (emission,) = assemble([(_PHOSPHO(), "ordered", "r1")], {}, library)
    assert len(emission.rules) == 3
    assert set(emission.parameters) == {"r1_kf", "r1_kr", "r1_kc1", "r1_kc2"}
    assert model.monomers["AKT1"].site_states["T308"] == ["u", "p"]
    assert emission.sites_added["AKT1"]["T308"] == ["u", "p"]
    assert model.rules[emission.rules[0]].is_reversible


def test_a_rate_may_read_amounts_and_time():
    scheme = "enz() + sub(mod='off') >> enz() + sub(mod='on') @ kc/(Km + amount(sub(mod='off'))) * exp(-time/tau)"
    library = dict(M.REGISTRY)
    library[("Phosphorylation", "decaying_mm")] = M.written(
        {"statement_type": "Phosphorylation", "policy": "decaying_mm", "scheme": scheme,
         "parameters": ["kc", "Km", "tau"]},
    )
    model, (emission,) = assemble([(_PHOSPHO(), "decaying_mm", "r1")], {}, library)
    assert set(emission.parameters) == {"r1_kc", "r1_Km", "r1_tau"}
    expr = model.rules[emission.rules[0]].rate_forward.expr
    assert "time" in str(expr) and "amount" in str(expr)


def _inhibited(scheme: str, stmt):
    library = dict(M.REGISTRY)
    library[("Phosphorylation", "inhibited")] = M.written(
        {"statement_type": "Phosphorylation", "policy": "inhibited", "scheme": scheme,
         "parameters": ["kf", "Ki"]},
    )
    return assemble([(stmt, "inhibited", "r1")], {}, library)


@pytest.mark.parametrize(
    "scheme",
    [
        "enz() + sub(mod='off') >> enz() + sub(mod='on') @ kf/(1 + amount(PTEN)/Ki)",
        "enz() + sub(mod='off') >> enz() + sub(mod='on') @ kf/(1 + amount(PTEN{pS380})/Ki)",
        # Mass action reads a reactant, and this one goes back unchanged.
        "enz() + sub(mod='off') + PTEN() >> enz() + sub(mod='on') + PTEN() @ kf/Ki",
    ],
)
def test_a_scheme_reads_no_agent_its_statement_does_not_name(scheme):
    """PEtab-MCP#122: `EGFR phosphorylates AKT1` read PTEN in its rate, so the statement said
    nothing of what slowed it. Each form is refused naming PTEN and the row it would be."""
    with pytest.raises(MechanismError) as refused:
        _inhibited(scheme, _PHOSPHO())
    assert re.search(
        r"row 'r1': mechanism 'inhibited' reads PTEN.*, which its statement does not name\. .*"
        r"`x: PTEN(\{pS380\})? inhibits EGFR`.*`bindings=\{\"x\+r1\": \.\.\.\}`",
        str(refused.value),
    )


def test_a_scheme_reads_a_partner_its_statement_names():
    """The same rate, with EGFR stated as not bound to PTEN: `amount(PTEN)` reads PTEN as the
    statement writes it, phosphorylated."""
    p_pten = Agent("PTEN", mods=[ModCondition("phosphorylation", "S", "380")])
    stmt = Phosphorylation(
        Agent("EGFR", bound_conditions=[BoundCondition(p_pten, False)]), Agent("AKT1"), "S", "473"
    )
    model, (emission,) = _inhibited(
        "enz() + sub(mod='off') >> enz() + sub(mod='on') @ kf/(1 + amount(PTEN)/Ki)", stmt
    )
    (amount,) = (o for o in model.observables if "amount" in o.name)
    assert str(amount.reaction_pattern) == "PTEN(S380='p')"


#: A drug that sequesters the enzyme, which acts only free of it.
@pytest.mark.parametrize(
    "scheme, match",
    [
        ("enz() + sub() >> enz() + sub()", "rate after `@`"),
        ("enz() + sub() | enz() % sub() @ kf", "takes 2 rate"),
        ("enz() + sub(mod='half') >> enz() + sub(mod='on') @ kf", "'off' or 'on'"),
        ("enz() + sub(mod=1.5) >> enz() + sub() @ kf", "site value"),
        ("enz() + sub() >> enz() + sub() @ hill(kf)", "no function"),
        ("enz() + sub() + enz() @ kf", "reactants >> products"),
        ("enz() + sub() >> enz() + sub() @ kf | kf", "is not allowed"),
        ("enz() + sub() >> enz() + sub() @ kf*exp()", "takes one argument"),
        # A bond across `+` reached the agent as PySB's own "Dangling bond(s) [1] in TGFbR(b=1)".
        ("enz(b=None) + sub(e=None) >> enz(b=1) + sub(e=1) @ kf",
         r"bond 1 joins `enz\(b=1\)` and `sub\(e=1\)`, which `\+` writes as two complexes: join "
         r"them with `%`, `enz\(b=1\) % sub\(e=1\)`"),
        ("enz(b=None) + sub(e=None) >> enz(b=None) % sub(e=1) @ kf",
         r"bond 1 is on 1 site\(s\) of its complex \(sub\(e=1\)\), not two"),
        ("enz() + sub() >> enz() + sub() @ kf*amount(sub(e=1))",
         r"rate 'kf\*amount\(sub\(e=1\)\)': bond 1 is on 1 site"),
    ],
)
def test_a_scheme_that_does_not_read_is_refused(scheme, match):
    with pytest.raises(MechanismError, match=match):
        library = dict(M.REGISTRY)
        library[("Phosphorylation", "bad")] = M.written(
            {"statement_type": "Phosphorylation", "policy": "bad", "scheme": scheme,
             "parameters": ["kf"]},
        )
        assemble([(_PHOSPHO(), "bad", "r1")], {}, library)


@pytest.mark.parametrize(
    "scheme, match",
    [
        # AKT1's S473 takes 'u' and 'p': a rule needing 'x' never fires.
        ("enz() + sub(S473='x') >> enz() + sub(S473='p') @ kf",
         r"state AKT1's site 'S473' does not take; AKT1's sites are S473 \['u', 'p'\]"),
        # Nothing gives EGFR a kinase activity, so nothing would ever make it active.
        ("enz(act='active') + sub(mod='off') >> enz(act='active') + sub(mod='on') @ kf",
         "site 'kinase', which EGFR does not have; EGFR has no sites"),
        # A site added with one state starts every AKT1 phosphorylated at T308.
        ("enz() + sub(mod='off', T308='p') >> enz() + sub(mod='on', T308='p') @ kf",
         "adds site 'T308' to AKT1 with the one state 'p'"),
        # Slips of AKT1's own S473, each a new two-state site the rules would move alone.
        ("enz() + sub(mod='off', s473='u') >> enz() + sub(mod='on', s473='p') @ kf",
         r"adds site 's473' to AKT1: did you mean 'S473'\? AKT1's sites are S473"),
        ("enz() + sub(mod='off', pS473='u') >> enz() + sub(mod='on', pS473='p') @ kf",
         "did you mean 'S473'"),
    ],
)
def test_a_scheme_names_only_states_its_molecules_take(scheme, match):
    """A rule naming a state its molecule never takes never fires, and nothing said so."""
    library = dict(M.REGISTRY)
    library[("Phosphorylation", "bad")] = M.written(
        {"statement_type": "Phosphorylation", "policy": "bad", "scheme": scheme,
         "parameters": ["kf"]}
    )
    with pytest.raises(MechanismError, match=match):
        assemble([(_PHOSPHO(), "bad", "r1")], {}, library)


def _assemble_written(scheme, entities=None):
    library = dict(M.REGISTRY)
    library[("Phosphorylation", "w")] = M.written(
        {"statement_type": "Phosphorylation", "policy": "w", "scheme": scheme, "parameters": ["kf"]}
    )
    return assemble([(_PHOSPHO(), "w", "r1")], entities or {}, library)


@pytest.mark.parametrize(
    ("rate", "read"),
    [
        # in any spelling but `ast.unparse`'s an amount was not found again, and raised TypeError
        ("kf^(2*amount( sub ))", "r1_kf**(2*r1_rate0_0_amount0)"),
        ('kf^(2*amount(sub(mod = "off")))', "r1_kf**(2*r1_rate0_0_amount0)"),
        ("(time)", "time"),  # raised KeyError, as a parameter's bare name
        ("kf*sqrt(1e-400)", "1.0e-200*r1_kf"),  # 0 as a Python float
    ],
)
def test_a_rate_reads_as_written_however_it_is_spelt(rate, read):
    model, _ = _assemble_written(
        f"sub(mod='off') >> sub(mod='on') @ {rate}\nsub(mod='on') >> sub(mod='off') @ kf"
    )
    (expression,) = model.expressions
    assert str(expression.expr) == read


def test_a_scheme_rate_calls_no_builtin(tmp_path):
    """Python reads a name by its NFKC form, so a full-width `p` called `open`."""
    made = tmp_path / "made"
    with pytest.raises(MechanismError):
        _assemble_written("enz() + sub(mod='off') >> enz() + sub(mod='on') "
                          f"@ kf*amount( o\uff50en(file='{made}', mode='w') )")
    assert not made.exists()


def test_numbered_sites_a_scheme_adds_are_not_slips_of_each_other():
    """`dom1` and `dom2` differ by one character but are two sites, not a slip of one name."""
    model, _ = _assemble_written(
        "enz() + sub(mod='off', dom1='a', dom2='a') >> enz() + sub(mod='on', dom1='b', dom2='b') @ kf"
    )
    assert model.monomers["AKT1"].site_states["dom2"] == ["a", "b"]


def test_a_state_on_a_binding_site_is_refused_naming_it_one():
    entities = {"AKT1": Agent("AKT1", bound_conditions=[BoundCondition(Agent("PDK1"))])}
    with pytest.raises(MechanismError, match=r"site 'pdk1' does not take; .*pdk1 \(binding\)"):
        _assemble_written("enz() + sub(pdk1='x') >> enz() + sub(pdk1='x') @ kf", entities)


@pytest.mark.parametrize(
    "agent, scheme, match",
    [
        # `act` on a phosphorylation's enzyme is its kinase activity; the agents had written it
        # for the one activity EGFR has, and the message named both sites but not what to write.
        (Agent("EGFR", activity=ActivityCondition("activity", True)),
         "enz(act='active') + sub(mod='off') >> enz(act='active') + sub(mod='on') @ kf",
         r"site 'kinase', which EGFR does not have; EGFR's sites are activity \['inactive', "
         r"'active'\]. Write `enz\(activity='active'\)` instead"),
        (Agent("EGFR", mods=[ModCondition("phosphorylation", "Y", "1068")]),
         "enz(mod='on') + sub(mod='off') >> enz(mod='on') + sub(mod='on') @ kf",
         r"site 'S473', which EGFR does not have; .* Write `enz\(Y1068='p'\)` instead"),
    ],
)
def test_a_site_the_molecule_lacks_names_the_one_to_write(agent, scheme, match):
    with pytest.raises(MechanismError, match=match):
        _assemble_written(scheme, {"EGFR": agent})


def test_mod_outside_a_modification_names_the_agents_own_site():
    """`subj(mod='on')` on an Inhibition, meaning the phosphorylated subject, was refused as "`mod`
    is a modification statement's own site", with nothing on how to say it."""
    irs1 = Agent("IRS1", mods=[ModCondition("phosphorylation", "Y", "612")])
    library = dict(M.REGISTRY)
    library[("Inhibition", "w")] = M.written(
        {"statement_type": "Inhibition", "policy": "w", "parameters": ["kf"],
         "scheme": "subj(mod='on') + obj(act='active') >> subj(mod='on') + obj(act='inactive') @ kf"},
    )
    with pytest.raises(
        MechanismError,
        match=r"Inhibition is none. Write the site itself, as `subj\(Y612='p'\)`, or the "
        r"modification on the row's agent, .*; IRS1's sites are Y612 \['u', 'p'\]",
    ):
        assemble([(Inhibition(irs1, Agent("PI3K")), "w", "r1")], {}, library)


def _scheme(rate, parameters=("kf",), problem_ids=None):
    """A phosphorylation at ``rate``, written as a scheme declaring ``parameters``."""
    return M.written(
        {"statement_type": "Phosphorylation", "policy": "s", "parameters": list(parameters),
         "scheme": f"enz() + sub(mod='off') >> enz() + sub(mod='on') @ {rate}"},
        problem_ids,
    )


def test_a_scheme_rate_names_only_the_parameters_it_declares():
    """A scheme minted every name it met, so a typo or a problem's own id became a new constant
    fitted in its place."""
    with pytest.raises(MechanismError, match=r"names \['kff'\].*Did you mean: kff -> 'kf'"):
        _scheme("kff")
    with pytest.raises(MechanismError, match=r"`parameters`"):
        _scheme("kf*kr")
    with pytest.raises(MechanismError, match=r"declares \['kr'\].*never names"):
        _scheme("kf", ("kf", "kr"))


def test_a_scheme_rate_reads_a_role_only_as_its_amount():
    """A bare role was told to be declared in `parameters`, and the refusal did not say that a
    `rate` reads it bare (#193)."""
    with pytest.raises(MechanismError, match=r"Write `amount\(sub\)`") as exc:
        _scheme("kf*sub")
    assert "only as `amount(<pattern>)`" in str(exc.value)
    assert "`parameters`" not in str(exc.value)


@pytest.mark.parametrize("rate", ["piecewise(kf, 1, 0)", "piecewise(kf)",
                                  "piecewise(kf, 0 < time < 1, 0)"])
def test_a_schemes_piecewise_takes_comparisons(rate):
    with pytest.raises(MechanismError, match=r"piecewise reads \(value, condition, ..., otherwise"):
        _scheme(rate)


def test_a_schemes_piecewise_keeps_its_condition_and_is_shown_as_written():
    """A parameter's seeded value decides no condition of it (`ko > 0`, true of a positive one)."""
    library = dict(M.REGISTRY)
    library["Phosphorylation", "s"] = _scheme("kf*piecewise(1, ko > 0, 0)", ("kf", "ko"))
    row = Phosphorylation(Agent("E"), Agent("S"), "S", "1")
    model, _ = assemble([(row, "s", "z")], {}, library)
    assert model.rules[0].rate_forward.expr.atoms(sympy.Piecewise)
    assert S.describe("Phosphorylation", "s", library).endswith(
        "@ kf*piecewise(1, ko > 0, 0)")


def test_a_scheme_rate_does_not_read_a_starting_amount():
    """A scheme minted `@ kf*EGF_init` as a constant `r1_EGF_init`, fitted apart from EGF's start."""
    with pytest.raises(MechanismError, match=r"\['EGF_init'\].*`amount\(<pattern>\)`"):
        _scheme("kf*EGF_init")


_IDS = {"d": M.SHIPPED, "EGF_0": M.CONDITION, "pERK": M.SPECIES}


@pytest.mark.parametrize(
    "name, match",
    [
        ("d", r"`d` is a parameter the problem ships\. A problem parameter or condition input "
              r"enters through a row's binding"),
        ("EGF_0", r"`EGF_0` is a condition input\. .*`K=EGF_0` "
                  r"\(`bindings=\{\"r1\": \"<policy> K=EGF_0\"\}`\)"),
        ("pERK", r"`pERK`: a species of the entity map, read as the amount of the agent it maps "
                 r"to, written by that agent's own name and sites, not by this id"),
    ],
)
def test_a_problem_id_in_a_scheme_rate_says_how_it_enters(name, match):
    """A shipped FIXED `d`, written in a scheme's rate, became a new estimated `r_d`."""
    with pytest.raises(MechanismError, match=match):
        _scheme(f"kf*{name}", problem_ids=_IDS)


def test_a_problem_id_gets_only_its_own_remedy():
    """A shipped start, `A_init`, was offered the binding, which then failed where the seed makes
    `A_init` again; a shipped `kd` beside a declared `k` was offered "did you mean 'k'"."""
    ids = {"A_init": M.SHIPPED, "kd": M.SHIPPED}
    with pytest.raises(MechanismError) as refused:
        _scheme("kf*A_init", problem_ids=ids)
    assert "starts at" in str(refused.value) and "binding" not in str(refused.value)
    with pytest.raises(MechanismError) as refused:
        _scheme("k*kd", ("k",), ids)
    assert "binding" in str(refused.value) and "Did you mean" not in str(refused.value)


def test_a_declared_parameter_may_not_take_a_problem_id():
    with pytest.raises(MechanismError, match=r"declares \['d'\].*name yours apart.*row's binding"):
        _scheme("kf*d", ("kf", "d"), _IDS)


_DIMER = Agent("M", mods=[ModCondition("phosphorylation", "S", "1", False)])
_DIMER.bound_conditions = [BoundCondition(deepcopy(_DIMER), True)]
_DIMER_OF_ANY = Agent("M", mods=_DIMER.mods, bound_conditions=[BoundCondition(Agent("M"), True)])
_DIMER_ON = Agent("M", mods=[ModCondition("phosphorylation", "S", "1")])
_DIMER_ON.bound_conditions = [BoundCondition(deepcopy(_DIMER_ON), True)]
_M_FREE = Agent("M", mods=[ModCondition("phosphorylation", "S", "1", False)],
                bound_conditions=[BoundCondition(Agent("M"), False)])


@pytest.mark.parametrize("row, scheme, base", [
    (Conversion(None, [_DIMER], [_DIMER_ON]), "obj_from() >> obj_to() @ k", "mass_action"),
    (Conversion(None, [_DIMER], []), "obj_from() >> None @ k", "mass_action"),
    (Conversion(None, [_DIMER_OF_ANY], []), "obj_from() >> None @ k delete_molecules", "release"),
    (Conversion(None, [_DIMER], [_M_FREE, _M_FREE]), "obj_from() >> obj_to_0() + obj_to_1() @ k",
     "mass_action"),
    (Conversion(Agent("E"), [_M_FREE, _M_FREE], [_DIMER]),
     "subj() + obj_from_0() + obj_from_1() >> subj() + obj_to() @ k", "mass_action"),
    (PopulationTransition(_DIMER, _DIMER_ON), "source() >> target() @ k", "mass_action"),
])
def test_a_conversions_role_is_the_complex_its_row_writes(row, scheme, base):
    """As the library's entry takes it: both molecules of a dimer turn, not one with something
    on it."""
    library, stype = dict(M.REGISTRY), type(row).__name__
    library[stype, "own"] = M.written({"statement_type": stype, "policy": "own", "scheme": scheme,
                                       "parameters": ["k"]})
    built = [assemble([(row, policy, "z")], {}, library)[0].rules[0] for policy in ("own", base)]
    assert len({str(rule.rule_expression) for rule in built}) == 1
    assert built[0].delete_molecules == built[1].delete_molecules


@pytest.mark.parametrize("rate, value", [
    ("k*2^(n+1)", "k*2**(n + 1)"),
    ("k^(2*n)", "k**(2*n)"),
    ("k/(1 + n)^(n - 1)^2", "k/(1 + n)**((n - 1)**2)"),
    ("-k^2*n", "-(k**2)*n")])
@pytest.mark.parametrize("types, reaction", [
    ("Conversion", "obj_from() >> obj_to()"),
    ("Conversion+Conversion", "obj_from_0() >> obj_to_1()")])
def test_a_rate_keeps_the_brackets_of_its_exponents(types, reaction, rate, value):
    """`^` is a power, binding tighter than all else, however the rate is written back out."""
    library = dict(M.REGISTRY)
    library[types, "own"] = M.written({
        "statement_type": types, "policy": "own", "scheme": f"{reaction} @ {rate}",
        "parameters": ["k", "n"]})
    a, b, c = map(Agent, "ABC")
    rows = [(Conversion(None, [x], [y]), "own", p, None, "r+q" if "+" in types else None)
            for x, y, p in ((a, b, "r"), (b, c, "q"))][:len(types.split("+"))]
    model, _ = assemble(rows, {}, library)
    (built,) = (r.rate_forward.expr for r in model.rules)
    plain = {x: sympy.Symbol(x.name.rpartition("_")[2]) for x in built.free_symbols}
    assert sympy.simplify(built.xreplace(plain) - sympy.sympify(value)) == 0


def test_a_mechanism_is_a_scheme():
    with pytest.raises(MechanismError, match="'own' gives no `scheme`"):
        M.written({"statement_type": "Phosphorylation", "policy": "own"})


def test_a_builtin_name_is_refused_for_a_scheme():
    with pytest.raises(MechanismError, match="built-in"):
        M.written(
            {"statement_type": "Phosphorylation", "policy": "indra_two_step",
             "scheme": "enz() + sub() >> enz() + sub() @ k"},
        )


def test_a_role_the_statement_leaves_empty_is_refused_naming_the_row():
    """`the statement gives no subj` named neither row nor statement type, and the agent guessed
    which row (bachmann, isensee, lucarelli, blasi; #251)."""
    library = dict(M.REGISTRY)
    library[("IncreaseAmount", "syn")] = M.written(
        {"statement_type": "IncreaseAmount", "policy": "syn", "parameters": ["k"],
         "scheme": "subj() >> subj() + obj() @ k"},
    )
    with pytest.raises(MechanismError, match=r"row 'b_syn': mechanism 'syn' reads `subj`, which "
                       r"`B is produced` leaves empty\. `E increases B`"):
        assemble([(IncreaseAmount(None, Agent("B")), "syn", "b_syn")], {}, library)


# -- joint bindings: one rule over several rows -----------------------------------------------
_MEK, _ERK = Agent("MEK"), Agent("ERK")


def _joint(rate, *stmts, binding=None, parameters=("kf", "kr", "kc")):
    """``stmts`` as rows r1, r2... under one joint binding, their scheme at
    ``rate``, which reads each amount by its role alone (:func:`laws.scheme_for`)."""
    library = dict(M.REGISTRY)
    stmt_type = "+".join(type(s).__name__ for s in stmts)
    library[(stmt_type, "joint")] = M.written(
        {"statement_type": stmt_type, "policy": "joint", "parameters": list(parameters),
         "scheme": scheme_for(stmts, rate)})
    key = "+".join(f"r{i + 1}" for i in range(len(stmts)))
    return assemble(
        [(s, "joint", f"r{i + 1}", binding, key) for i, s in enumerate(stmts)], {}, library
    )


@pytest.mark.parametrize("scheme, match", [
    ("sub_0(mod_0='off') | sub_0(mod_0='on') @ k, k", "their scheme is one `>>` rule"),
    ("sub_0(mod_0='off') >> sub_0(mod_0='on') @ k\nsub_1(mod_1='off') >> sub_1(mod_1='on') @ k",
     "their scheme is one `>>` rule"),
    ("sub_1(mod='off') >> sub_1(mod='on') @ k", r"name each row's own .*`mod_0`, `mod_1`"),
    ("sub_1(mod_1='off') >> sub_1(mod_1='on') @ k*amount(sub_0(mod_0='on'))",
     r"is read as its row writes it: write the role alone \(`sub_0`\)"),
    ("sub_1(mod_1='off') >> sub_1(mod_1='on') @ k*amount(RAF)", r"`amount\(RAF\)` is no role"),
    # Read nowhere, RAF would leave no trace; another reaction is none the rows are.
    ("sub_1(mod_1='off') >> sub_1(mod_1='on') @ k", r"RAF, an input of it, is read nowhere"),
    ("sub_1(mod_1='off') >> None @ k", r"added up: the nearest they come "
                                       r"is `ERK\{-pT185\} -> ERK\{pT185\}`"),
    ("sub_1(mod_1='off') >> sub_1(mod_1='on') + Q() @ k", r"gives no Q"),
])
def test_a_joint_scheme_is_one_rule_of_a_reaction_its_rows_are(scheme, match):
    library = dict(M.REGISTRY)
    types = "Phosphorylation+Phosphorylation"
    with pytest.raises(MechanismError, match=match):
        library[types, "own"] = M.written({"statement_type": types, "policy": "own",
                                           "scheme": scheme, "parameters": ["k"]})
        assemble([(s, "own", p, None, "r1+r2") for s, p in
                    ((_RAF_MEK, "r1"), (_MEK_ERK, "r2"))], {}, library)


@pytest.mark.parametrize("scheme", [
    "sub(mod_1='off') >> sub(mod_1='on') @ k*amount(enz)/(1 + amount(subj))",
    "sub(mod_1='off', l=1) % subj(s=1) >> sub(mod_1='on', l=1) % subj(s=1) @ "
    "k*amount(enz)/(1 + amount(subj))"])
def test_a_role_of_a_joint_scheme_is_the_complex_its_row_writes(scheme):
    """S with the L it is bound to, which the reaction leaves as it is, so L is its input."""
    library, types = dict(M.REGISTRY), "Inhibition+Phosphorylation"
    library[types, "own"] = M.written({"statement_type": types, "policy": "own", "scheme": scheme,
                                       "parameters": ["k"]})
    bound = Agent("S", bound_conditions=[BoundCondition(Agent("L"), True)])
    model, (end, _) = assemble(
        [(Inhibition(Agent("L"), Agent("K")), "own", "x", None, "x+p"),
         (Phosphorylation(Agent("K"), bound, "S", "1"), "own", "p", None, "x+p"),
         (Complex([Agent("L"), Agent("S")]), "indra_default", "b")], {}, library)
    assert str(model.rules["x_p_r0"].rule_expression) == (
        "S(l=1, S1='u') % L(s=1) >> S(l=1, S1='p') % L(s=1)")
    assert {k: [a["name"] for a in v] for k, v in end.implied.items()} == {
        "inhibited_by": ["L"], "activated_by": ["K"]}


def test_a_joint_scheme_reads_what_its_rule_gives_back():
    """BioNetGen multiplies by an enzyme written on both sides, each species of it once, so it is
    one of the rate's names, as `amount(<role>)` in the rate is: the same model."""
    library, built = dict(M.REGISTRY), []
    types = "Phosphorylation+Phosphorylation"
    for policy, scheme in (
            ("read", "sub_1(mod_1='off') >> sub_1(mod_1='on') @ amount(enz_0)*k"),
            ("kept", "enz_0() + sub_1(mod_1='off') >> enz_0() + sub_1(mod_1='on') @ k")):
        library[types, policy] = M.written({"statement_type": types, "policy": policy,
                                            "scheme": scheme, "parameters": ["k"]})
        model, (end,) = assemble([(s, policy, p, None, "r1+r2") for s, p in
                                      ((_RAF_MEK, "r1"), (_MEK_ERK, "r2"))], {}, library)
        built.append((str(model.rules[0].rule_expression), str(
            model.rules[0].rate_forward.expr).replace("_each_", "_"), end.implied))
    assert built[0] == built[1] and set(end.implied) == {"activated_by"}


# -- a causal chain coarse-grained into one rate law ------------------------------------------
_RAF = Agent("RAF")
_P_MEK = Agent("MEK", mods=[ModCondition("phosphorylation", "S", "218")])
_RAF_MEK = Phosphorylation(_RAF, _MEK, "S", "218")
_MEK_ERK = Phosphorylation(_P_MEK, _ERK, "T", "185")


_SORAFENIB_RAF = Inhibition(Agent("sorafenib"), _RAF, "kinase")


@pytest.mark.parametrize(
    "upstream, rate, reaction, expected, implied",
    [
        # MEK, which RAF's step changes, folds out of the reaction, and pS218 with it; RAF, the
        # input, is in the rate as the "activated by RAF" the chain implies...
        (_RAF_MEK, "kcat*enz_0/(K + enz_0)", "ERK(T185='u') >> ERK(T185='p')",
         "r1_r2_activated_by_0*r1_r2_kcat/(r1_r2_activated_by_0 + r1_r2_K)", ["activated_by"]),
        # A regulator as a statement of its own: "RAF phosphorylates MEK, inhibited by sorafenib",
        # RAF folded away, read in the rate here.
        (_SORAFENIB_RAF, "kcat*enz_1/(1 + subj_0/K)", "MEK(S218='u') >> MEK(S218='p')",
         "r1_r2_activated_by_0*r1_r2_kcat/(r1_r2_inhibited_by_0/r1_r2_K + 1)",
         ["inhibited_by", "activated_by"]),
    ],
)
def test_a_joint_rate_coarse_grains_a_chain_into_the_reaction_of_its_end(
    upstream, rate, reaction, expected, implied
):
    """A chain's scheme is its rows' reaction: one rule, shared by both rows, its output a
    reactant. What the rows fold away is gone from it, and each driver the rate reads is the
    regulator the chain gives it."""
    end = _MEK_ERK if upstream is _RAF_MEK else _RAF_MEK
    parameters = ["kcat", "K"] if "K" in rate else ["kcat"]
    model, (built,) = _joint(rate, upstream, end, binding={"kcat": "k_on"},
                             parameters=parameters)
    assert len(model.rules) == 1 and "k_on" in built.parameters
    assert (list(built.implied), built.rows) == (implied, ("r1", "r2"))
    (rule,) = model.rules
    assert str(rule.rule_expression) == reaction
    rate = rule.rate_forward.expr
    assert getattr(rate, "name", str(rate)) == expected.replace("r1_r2_kcat", "k_on")


_P_ERK = Agent("ERK", mods=[ModCondition("phosphorylation", "T", "185")])
_RAF_MEK_222 = Phosphorylation(_RAF, _MEK, "S", "222")
_PP_MEK = Agent("MEK", mods=[ModCondition("phosphorylation", "S", "218"),
                            ModCondition("phosphorylation", "S", "222")])


@pytest.mark.parametrize(
    "stmts, rate, reaction, implied",
    [
        # RAF catalysing two folded rows drives the end once.
        ((_RAF_MEK, _RAF_MEK_222, Phosphorylation(_PP_MEK, _ERK, "T", "185")),
         "kcat*enz_0", "ERK(T185='u') >> ERK(T185='p')", {"activated_by": ["RAF"]}),
        # ...and where its two ways disagree, making the catalyst and taking it away, it claims
        # no direction.
        ((_RAF_MEK, Dephosphorylation(_RAF, _MEK, "S", "218"), _MEK_ERK),
         "kcat*enz_0", "ERK(T185='u') >> ERK(T185='p')", {"modulated_by": ["RAF"]}),
        # RAF, the input, is what the end changes: read, it takes part, no regulator of it.
        ((Phosphorylation(Agent("RAF", mods=[ModCondition("phosphorylation", "S", "338", False)]),
                          _MEK, "S", "218"), Phosphorylation(_P_MEK, _RAF, "S", "338")),
         "kcat*enz_0", "RAF(S338='u') >> RAF(S338='p')", {}),
        # A self-modification is driven by its enzyme, here the active EGFR EGF makes.
        ((Activation(Agent("EGF"), Agent("EGFR"), "kinase"),
          Autophosphorylation(Agent("EGFR", activity=ActivityCondition("kinase", True)), "Y",
                              "1068")),
         "kcat*subj", "EGFR(Y1068='u') >> EGFR(Y1068='p')", {"activated_by": ["EGF"]}),
    ],
)
def test_a_chain_keeps_what_its_end_changes_and_reads_each_driver_once(
    stmts, rate, reaction, implied
):
    model, emissions = _joint(rate, *stmts, parameters=["kcat"])
    (rule,) = model.rules
    assert str(rule.rule_expression) == reaction
    end = emissions[-1]
    assert {k: [a["name"] for a in given] for k, given in end.implied.items()} == implied


_A, _B, _C, _PP = Agent("A"), Agent("B"), Agent("C"), Agent("PP")
_A_ON = Agent("A", activity=ActivityCondition("activity", True))
_U, _P = "'u'", "'p'"


@pytest.mark.parametrize(
    "stmts, rate, reaction, implied",
    [
        # A conversion feeding what the last row takes composes into its reaction: A -> B -> C.
        ((Conversion(None, [_A], [_B]), Conversion(None, [_B], [_C])), "k", "A() >> C()", {}),
        # The step's catalyst speeds the composed reaction, read or left to the constant.
        ((Conversion(Agent("E"), [_A], [_B]), Conversion(None, [_B], [_C])), "k*subj",
         "A() >> C()", {"activated_by": ["E"]}),
        ((Conversion(Agent("E"), [_A], [_B]), Conversion(None, [_B], [_C])), "k", "A() >> C()", {}),
        # Two phosphorylations of one molecule, one step; MEK, unread, is in its constant.
        ((Phosphorylation(_MEK, _ERK, "T", "185"), Phosphorylation(_MEK, _P_ERK, "Y", "187")), "k",
         f"ERK(T185={_U}, Y187={_U}) >> ERK(T185={_P}, Y187={_P})", {}),
        # Their removal composes alike.
        ((Dephosphorylation(_PP, Agent("ERK", mods=[ModCondition("phosphorylation", "Y", "187")]),
                            "T", "185"),
          Dephosphorylation(_PP, Agent("ERK", mods=[
              ModCondition("phosphorylation", "T", "185", False)]), "Y", "187")), "k",
         f"ERK(Y187={_P}, T185={_P}) >> ERK(Y187={_U}, T185={_U})", {}),
        # A phosphatase on the path speeds it too, the kinase of the step before an input.
        ((Phosphorylation(_MEK, Agent("ERK", mods=[ModCondition("phosphorylation", "Y", "187")]),
                          "T", "185"), Dephosphorylation(_PP, _P_ERK, "Y", "187")), "k*enz_0",
         f"ERK(Y187={_P}, T185={_U}) >> ERK(Y187={_U}, T185={_P})",
         {"activated_by": ["MEK"]}),
        # A control row composes nothing: D0 inhibiting A is an input of A's conversion.
        ((Inhibition(Agent("D0"), _A), Conversion(None, [_A_ON], [_B])), "k/(1 + subj_0/K)",
         "A() >> B()", {"inhibited_by": ["D0"]}),
        ((Activation(Agent("X"), _A), Conversion(None, [_A_ON], [_B])), "k*subj_0", "A() >> B()",
         {"activated_by": ["X"]}),
        # A phosphatase leaving the form an enzyme autophosphorylates is a step of it, and speeds
        # it, though that form also drives it.
        ((Dephosphorylation(_PP, _MEK, "S", "218"),
          Autophosphorylation(Agent("MEK", mods=[ModCondition("phosphorylation", "S", "218", False)]),
                              "T", "1")),
         "k*enz_0", f"MEK(S218={_P}, T1={_U}) >> MEK(S218={_U}, T1={_P})",
         {"activated_by": ["PP"]}),
    ],
)
def test_a_chain_composes_its_conversions_and_reads_its_control(stmts, rate, reaction, implied):
    params = [p for p in ("k", "K") if p in rate]
    model, emissions = _joint(rate, *stmts, parameters=params)
    (rule,) = model.rules
    assert str(rule.rule_expression) == reaction
    assert {k: [a["name"] for a in v] for k, v in emissions[-1].implied.items()} == implied


@pytest.mark.parametrize("rate, read", [
    ("k/(1 + subj/K)", {"CBL"}), ("k*enz/(1 + subj/K)", {"CBL", "SRC"})])
def test_a_joint_rate_has_an_enzyme_only_where_it_reads_it(rate, read):
    """The reaction takes none, so BioNetGen multiplies in none."""
    model, _ = _joint(rate, DecreaseAmount(Agent("CBL"), Agent("EGFR")),
                      Phosphorylation(Agent("SRC"), Agent("EGFR"), "Y", "845"),
                      parameters=["k", "K"])
    (rule,) = model.rules
    assert str(rule.rule_expression) == f"EGFR(Y845={_U}) >> EGFR(Y845={_P})"
    amounts = rule.rate_forward.expand_expr().atoms(pysb.Observable)
    assert {mp.monomer.name for o in amounts for cp in o.reaction_pattern.complex_patterns
            for mp in cp.monomer_patterns} == read


def test_a_chain_records_the_molecules_its_conversions_fold_away():
    """B of A -> B -> C; ERK between its two phosphorylations is the reaction's own."""
    _, (end,) = _joint("k", Conversion(None, [_A], [_B]), Conversion(None, [_B], [_C]),
                         parameters=["k"])
    assert end.folded == ("B",)
    _, (end,) = _joint("k", Phosphorylation(_MEK, _ERK, "T", "185"),
                         Phosphorylation(_MEK, _P_ERK, "Y", "187"), parameters=["k"])
    assert not end.folded


@pytest.mark.parametrize("lone_first", [True, False])
def test_a_chain_and_a_row_stating_what_its_end_strips_to_build_apart(lone_first):
    """`MEK{pS218} phosphorylates ERK` folded after RAF's step strips to `MEK phosphorylates ERK`,
    which a row of its own also states: each builds its own rule, the rows in either order."""
    library = dict(M.REGISTRY)
    library[("Phosphorylation+Phosphorylation", "fold")] = M.written(
        {"statement_type": "Phosphorylation+Phosphorylation", "policy": "fold",
         "scheme": "sub_1(mod_1='off') >> sub_1(mod_1='on') @ kcat*amount(enz_0)",
         "parameters": ["kcat"]})
    chain = [(_RAF_MEK, "fold", "r1", None, "r1+r2"),
             (_MEK_ERK, "fold", "r2", None, "r1+r2")]
    lone = [(Phosphorylation(_MEK, _ERK, "T", "185"), "indra_default", "r3")]
    model, emissions = assemble(lone + chain if lone_first else chain + lone, {}, library)
    by_prefix = {e.prefix: e for e in emissions}
    assert by_prefix["r1+r2"].rules == ("r1_r2_r0",) and by_prefix["r3"].rules != ("r1_r2_r0",)
    assert str(model.rules["r1_r2_r0"].rule_expression) == "ERK(T185='u') >> ERK(T185='p')"
    (lone_rule,) = by_prefix["r3"].rules
    assert str(model.rules[lone_rule].rule_expression) == (
        "MEK() + ERK(T185='u') >> MEK() + ERK(T185='p')"
    )


def test_a_reversible_line_making_a_molecule_its_left_writes_in_part_is_refused():
    """`source() | target()` beside a row phosphorylating A: the way back would make A unmodified,
    a dephosphorylation no row claims (BioNetGen refused the line before it was refused here)."""
    library = dict(M.REGISTRY)
    library[("PopulationTransition", "both")] = M.written(
        {"statement_type": "PopulationTransition", "policy": "both",
         "scheme": "source() | target() @ kf, kr", "parameters": ["kf", "kr"]})
    with pytest.raises(MechanismError, match=r"line 1, a `\|`, makes on its way back A\(S1='u'\) "
                                             r"where its left writes less"):
        assemble([(PopulationTransition(_A, _B), "both", "r1"),
                    (Phosphorylation(Agent("E"), _A, "S", "1"), M.INDRA_DEFAULT, "r2")],
                   {}, library)


def test_a_step_given_back_by_the_last_goes_round_out_of_the_composite():
    """E + S -> ES then ES -> E + P composes to S -> P: E, taken and given back, goes round."""
    model, _ = _joint("kcat/(Km + obj_from_1_0)",
                      Conversion(None, [Agent("E"), Agent("S")], [Agent("ES")]),
                      Conversion(None, [Agent("ES")], [Agent("E"), Agent("P")]),
                      parameters=["kcat", "Km"])
    (rule,) = model.rules
    assert str(rule.rule_expression) == "S() >> P()"


@pytest.mark.parametrize(
    "stmts, rate, match",
    [
        # Neither row drives the other's reaction.
        ((_MEK_ERK, _RAF_MEK), "kcat*enz_1",
         r"binding 'r1\+r2': each of its rows is a step of its scheme's reaction.* \['r1'\]"),
        # Rows that share no agent are two networks, not one chain.
        ((_RAF_MEK, Phosphorylation(Agent("X"), Agent("Y"), "S", "1")), "kcat",
         r"no path leads from \['r1'\] to what that makes"),
        # A binding holding back what the last row takes, read nowhere...
        ((Complex([_A, _B]),
                Conversion(None, [Agent("A", bound_conditions=[BoundCondition(_B, False)])],
                           [_C])), "kcat",
         r"row 'r1' folds into its rate with nothing carrying .*`members_1_0`"),
        # A binding the last row's molecule need not be free of, or a step making what a row takes
        # only bound to a partner nothing binds, drives nothing.
        ((Complex([_A, _B]), Conversion(None, [_A], [_C])), "kcat",
         r"no path leads from \['r1'\] to what that makes"),
        ((Conversion(None, [_A], [_B]),
                DecreaseAmount(None, Agent("B", bound_conditions=[BoundCondition(_C)]))),
         "kcat", r"no path leads from \['r1'\]"),
        ((DecreaseAmount(None, Agent("E")), Phosphorylation(Agent("E"), _A, "S", "2")),
         "kcat", r"no path leads from \['r1'\]"),
        # The input the last row changes, its reactant, carries nothing of the row it drives:
        # RAF -> MEK -> RAF{pS338} at `kcat` is MEK held constant.
        ((_RAF_MEK, Phosphorylation(_P_MEK, _RAF, "S", "338")), "kcat",
         r"row 'r1' folds into its rate with nothing carrying its effect"),
        # What the reaction makes acts on it: feedback, which its rate reads.
        ((Inhibition(_B, _A), Conversion(None, [_A_ON], [_B])), "kcat",
         r"row 'r1' .*: B, an input of it, is read nowhere: read it by its role"),
        # Two rows making what the last steps take, of two molecules: two reactions.
        ((Conversion(None, [_A], [_C]), Conversion(None, [Agent("D")], [_C]),
                Conversion(None, [_C], [_B])), "kcat",
         r"by row 'r2', its rows do another way, `D -> B`"),
    ],
)
def test_a_chain_is_refused_where_its_rows_do_not_drive_its_end(stmts, rate, match):
    with pytest.raises(MechanismError, match=match):
        _joint(rate, *stmts, parameters=["kcat"])


@pytest.mark.parametrize("scheme", [
    "source() >> target() @ k  # act='inactive'", "# mod='p'\nsource() >> target() @ k"])
def test_a_comment_in_a_scheme_is_none_of_it(scheme):
    written = {"statement_type": "PopulationTransition", "policy": "p", "parameters": ["k"]}
    policies = [M.written(written | {"scheme": s}) for s in (scheme, "source() >> target() @ k")]
    built = []
    for policy in policies:
        model, _ = assemble([(PopulationTransition(_A, _B), "p", "r")], {},
                              M.REGISTRY | {("PopulationTransition", "p"): policy})
        built.append((str(model.rules[0].rule_expression), str(model.monomers)))
    assert built[0] == built[1]
