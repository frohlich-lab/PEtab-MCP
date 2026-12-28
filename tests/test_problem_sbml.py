"""The SBML a set of statements builds for one PEtab problem: readout names, starting amounts,
inputs."""

from __future__ import annotations

import libsbml
import pytest
import sympy
from indra.statements import (
    Activation,
    ActivityCondition,
    Agent,
    BoundCondition,
    Dephosphorylation,
    Inhibition,
    ModCondition,
    Phosphorylation,
    Translocation,
)
from petab.v1.models.sbml_model import SbmlModel

from petab_mcp import mechanisms as M
from petab_mcp import problem_sbml as PS
from petab_mcp import reconcile as R
from petab_mcp.errors import MechanismError, ModelUpdateError
from petab_mcp.mechanisms import INDRA_DEFAULT
from petab_mcp.protocols import Input
from petab_mcp.statements import PopulationTransition

_PHOSPHO = Phosphorylation(Agent("MEK", db_refs={"HGNC": "6840"}), Agent("ERK"), "T", "185")
_TRANSITION = PopulationTransition(Agent("naive"), Agent("effector"))


def test_readouts_name_the_species_the_observables_read():
    """The fixed observable table reads species ids, so the export must define them. A readout
    that is one species names that species, modified forms included: left as a rule over it,
    every species looked disconnected from the data to the edit's reachability warning."""
    p_erk = Agent._from_json(
        {
            "name": "ERK",
            "mods": [{"mod_type": "phosphorylation", "residue": "T", "position": "185"}],
        }
    )
    antimony, _ = PS.to_antimony(
        [(_PHOSPHO, INDRA_DEFAULT, "r1"), (_TRANSITION, "mass_action", "r2")],
        {"naive": Agent("naive"), "pERK": p_erk},
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert sbml.getSpecies("naive").getName() == "naive()"
    assert sbml.getSpecies("pERK").getName() == "ERK(T185='p')"
    assert not any(sbml.getAssignmentRuleByVariable(s) for s in ("naive", "pERK"))


def test_an_input_is_held_to_its_protocol():
    """A dose is a fact about the experiment: its species sits under the protocol inputs.tsv
    declares, with no starting amount of its own, and every condition target the protocol names
    exists for the table to set — a warm start was refused for a condition column it had nowhere
    to put. The entity map need not name it: an empty one is enough."""
    ramp = "piecewise(EGF_0 + EGF_rate*time, time < EGF_end, 0)"
    antimony, _ = PS.to_antimony(
        [(Phosphorylation(Agent("EGF"), Agent("AKT")), INDRA_DEFAULT, "r1")],
        {},
        inputs=(Input("EGF", ramp, ("EGF_0", "EGF_rate", "EGF_end")),),
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert sbml.getSpecies("EGF").getBoundaryCondition()
    assert sbml.getAssignmentRuleByVariable("EGF") is not None
    assert sbml.getInitialAssignmentBySymbol("EGF") is None
    assert {"EGF_0", "EGF_rate", "EGF_end"} <= {p.getId() for p in sbml.getListOfParameters()}


def test_a_species_the_conditions_set_has_no_rule():
    """Conditions that set the species `Fsk` itself say it is an input: no file declares it a
    second time, and a rule `Fsk := Fsk` would read itself."""
    antimony, _ = PS.to_antimony(
        [(Phosphorylation(Agent("forskolin"), Agent("AKT")), INDRA_DEFAULT, "r1")],
        {"Fsk": Agent("forskolin")},
        targets=frozenset({"Fsk"}),
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert sbml.getAssignmentRuleByVariable("Fsk") is None
    assert sbml.getInitialAssignmentBySymbol("Fsk") is None


@pytest.mark.parametrize("name", ["S-1", "S 1"])
def test_a_condition_target_indra_renames_is_found(name):
    """INDRA names the monomer of `S-1` `S_1`. Looked up under the agent's own name, it was not
    found among the monomers: a KeyError, not a model."""
    antimony, _ = PS.to_antimony(
        [(Phosphorylation(Agent(name), Agent("AKT")), INDRA_DEFAULT, "r1")],
        {"Fsk": Agent(name)},
        targets=frozenset({"Fsk"}),
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert sbml.getInitialAssignmentBySymbol("Fsk") is None


def test_chained_dimers_are_refused_before_the_expansion():
    """Two kinds each dimerising with itself and with the other chain without end;
    refused only once BioNetGen had built every complex up to the cap, the refusal took 19 s on
    an idle machine and 251 s on a loaded one. The dimers its advice writes still build."""
    import time

    from indra.statements import Complex

    a, b = "STAT5A", "STAT5B"
    entities = {a: Agent(a), b: Agent(b)}
    start = time.perf_counter()
    with pytest.raises(ModelUpdateError, match=r"rows \['aa', 'ab', 'bb'\] bind .* into chains"):
        PS.to_antimony(
            [
                (Complex([Agent(a), Agent(a)]), INDRA_DEFAULT, "aa"),
                (Complex([Agent(a), Agent(b)]), INDRA_DEFAULT, "ab"),
                (Complex([Agent(b), Agent(b)]), INDRA_DEFAULT, "bb"),
            ],
            entities,
        )
    assert time.perf_counter() - start < 10

    def free(name, of):
        return Agent(name, bound_conditions=[BoundCondition(Agent(of), False)])

    rows = [
        (Complex([free(a, b), free(a, b)]), INDRA_DEFAULT, "aa"),
        (Complex([free(a, a), free(b, b)]), INDRA_DEFAULT, "ab"),
        (Complex([free(b, a), free(b, a)]), INDRA_DEFAULT, "bb"),
    ]
    assert "STAT5A" in PS.to_antimony(rows, entities)[0]


def test_what_is_made_starts_empty_and_what_is_modified_starts_present():
    """Effectors exist only once naive cells convert; a kinase that is only ever modified must be
    there at the start. The modified one's amount is `<monomer>_init`, not INDRA's
    `<monomer>_0`, which skipped EGF outright where the stimulus column is `EGF_0`."""
    antimony, _ = PS.to_antimony(
        [(_TRANSITION, "mass_action", "r1"), (_PHOSPHO, INDRA_DEFAULT, "r2")],
        {"effector": Agent("effector")},
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert sbml.getInitialAssignmentBySymbol("effector") is None
    present = {ia.getMath().getName() for ia in sbml.getListOfInitialAssignments()}
    assert present == {"naive_init", "MEK_init", "ERK_init"}


def test_a_species_two_readouts_read_is_named_once():
    """Renamed once per readout, the species took the second name and left the first defined by
    nothing, so what read the first read a parameter fitted in place of the species."""
    antimony, _ = PS.to_antimony(
        [(_TRANSITION, "mass_action", "r1")],
        {"naive": Agent("naive"), "naive_total": Agent("naive")},
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert sbml.getSpecies("naive") is not None
    assert sbml.getAssignmentRuleByVariable("naive_total").getMath().getName() == "naive"


def test_a_blinded_readout_stays_a_rule():
    """A `readout_*` symbol is a measurement mapping, which the lint accepts only as an assignment
    rule; renamed to the species it reads, the whole statement model was rejected."""
    antimony, _ = PS.to_antimony(
        [(_TRANSITION, "mass_action", "r1")], {"readout_naive": Agent("naive")}
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert sbml.getAssignmentRuleByVariable("readout_naive") is not None


def test_a_rate_may_read_time():
    """PySB lists `time` in a rate as a modifier species, which no species is, so every model
    whose rate read `time` was unreadable SBML."""
    library = dict(M.REGISTRY)
    library[("PopulationTransition", "waning")] = M.written(
        {
            "statement_type": "PopulationTransition",
            "policy": "waning",
            "scheme": "source() >> target() @ k*exp(-time)",
            "parameters": ["k"],
        },
    )
    antimony, _ = PS.to_antimony([(_TRANSITION, "waning", "r1")], {}, library)
    assert "r1_rate0_0 := r1_k/exp(time);" in antimony
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert [r.getNumModifiers() for r in sbml.getListOfReactions()] == [0]


def test_a_rate_may_switch_with_piecewise():
    """A rate that steps on an estimated day (Oliveira's transmission) or holds a term only while
    a dose is applied (Alkan's SN-38) had no written form, and was held as an input instead, a
    modelling claim the problem does not make (PEtabAgentBench#6). Both reach the SBML as one
    piecewise, through BioNetGen's `if`."""
    library = dict(M.REGISTRY)
    library[("PopulationTransition", "stepped")] = M.written(
        {
            "statement_type": "PopulationTransition",
            "policy": "stepped",
            "scheme": "source() >> target() @ piecewise(k_0, time < t_1, k_1)",
            "parameters": ["k_0", "k_1", "t_1"],
        },
    )
    library[("Activation+PopulationTransition", "while_dosed")] = M.written(
        {
            "statement_type": "Activation+PopulationTransition",
            "policy": "while_dosed",
            "scheme": "obj() >> target() @ k*piecewise(1, amount(subj) > 0, 0)",
            "parameters": ["k"],
        },
    )
    rows = [
        (_TRANSITION, "stepped", "r1"),
        (Activation(Agent("D"), Agent("A")), "while_dosed", "d", None, "d+r2"),
        (PopulationTransition(
            Agent("A", activity=ActivityCondition("activity", True)), Agent("B")),
         "while_dosed", "r2", None, "d+r2"),
    ]
    antimony, _ = PS.to_antimony(rows, {}, library)
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    for rate in ("r1_rate0_0", "d_r2_rate"):
        math = sbml.getAssignmentRuleByVariable(rate).getMath()
        assert "piecewise" in libsbml.formulaToL3String(math), rate


def test_a_piecewise_condition_must_compare():
    """A condition that is no comparison, or a comparison outside `piecewise`, is refused with how
    to write one, rather than read as sympy's truth value of a symbol."""
    for rate in ("k*piecewise(1, amount(subj), 0)", "k*(time < t_1)"):
        with pytest.raises(M.MechanismError, match="condition one comparison|"
                           "compare only in a piecewise|is not allowed"):
            M.written(
                {
                    "statement_type": "Activation+PopulationTransition",
                    "policy": "bad",
                    "scheme": f"source() >> target() @ {rate}",
                    "parameters": ["k", "t_1"] if "t_1" in rate else ["k"],
                },
            )


def test_reaction_ids_never_collide_with_the_models_own():
    """PySB numbers reactions `r0`, `r1`... whatever else bears the name: an agent's shared rate
    `r8` made the model unreadable SBML. Here the readout `r0` takes it."""
    antimony, _ = PS.to_antimony([(_TRANSITION, "mass_action", "conv")], {"r0": Agent("naive")})
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert sbml.getSpecies("r0").getName() == "naive()"
    assert [r.getId() for r in sbml.getListOfReactions()] == ["r_0"]
    antimony, _ = PS.to_antimony([(_TRANSITION, "mass_action", "conv")], {})
    assert "r0: __s0 => __s1; conv_k*__s0;" in antimony


def test_a_start_location_does_not_depend_on_row_order():
    """Without a cytoplasm among its locations, a monomer started in the first location INDRA met,
    so swapping two rows moved where it started."""
    from indra.statements import Translocation

    x = Agent("X")
    rows = [
        (Translocation(x, "nucleus", "mitochondria"), INDRA_DEFAULT, "r1"),
        (Translocation(x, "mitochondria", "nucleus"), INDRA_DEFAULT, "r2"),
    ]

    def started(rows):
        sbml = SbmlModel.from_antimony(PS.to_antimony(rows, {})[0]).sbml_model
        return [sbml.getSpecies(a.getSymbol()).getName() for a in sbml.getListOfInitialAssignments()]

    assert started(rows) == started(rows[::-1]) == ["X(loc='mitochondria')"]


def test_what_the_start_cannot_reach_starts_present():
    """Populations that only interconvert are each made by a rule, but nothing at the start makes
    them; with every made monomer started empty, as a diff of each rule's names had it, the model
    stayed zero. A made monomer the start does reach still starts empty."""
    antimony, _ = PS.to_antimony(
        [
            (_TRANSITION, "mass_action", "r1"),
            (PopulationTransition(Agent("A"), Agent("B")), "mass_action", "r2"),
            (PopulationTransition(Agent("B"), Agent("A")), "mass_action", "r3"),
        ],
        {},
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    present = {ia.getMath().getName() for ia in sbml.getListOfInitialAssignments()}
    assert present == {"naive_init", "A_init", "B_init"}


def test_a_complex_nothing_forms_is_refused():
    """The start holds free monomers only, so a kinase active only while bound to a partner no
    statement binds it to never acts; built anyway, its rate constant was one no fit could move."""
    raf = Agent("RAF", bound_conditions=[BoundCondition(Agent("RAS"))])
    with pytest.raises(ModelUpdateError, match=r"rows \['r1'\].*readouts \['RAF_RAS'\]"):
        PS.to_antimony(
            [(Phosphorylation(raf, Agent("MEK")), INDRA_DEFAULT, "r1")], {"RAF_RAS": raf}
        )


def test_a_rule_that_never_fires_points_to_seeds():
    """The refusal said everything starts free, which `seeds` made untrue, and never named it as
    the way to have the missing form present at t=0."""
    raf = Agent("RAF", bound_conditions=[BoundCondition(Agent("RAS"))])
    with pytest.raises(ModelUpdateError, match="declare it in `seeds`"):
        PS.to_antimony([(Phosphorylation(raf, Agent("MEK")), INDRA_DEFAULT, "r1")], {})


def _read_at(rate: str, *rows, seeds=None, reduce=True):
    """MEK phosphorylating ERK at T202 at ``rate``, beside ``rows``."""
    library = dict(M.REGISTRY)
    library[("Phosphorylation", "s")] = M.written(
        {"statement_type": "Phosphorylation", "policy": "s", "parameters": ["kc"],
         "scheme": f"enz() + sub(mod='off') >> enz() + sub(mod='on') @ {rate}"},
    )
    erk = Phosphorylation(Agent("MEK"), Agent("ERK"), "T", "202")
    return PS.to_antimony([(erk, "s", "p"), *rows], {}, library, seeds=seeds, reduce=reduce)


@pytest.mark.parametrize(
    "rate, match",
    [
        ("kc*amount(ERK{pT20})", r"no row but this one gives ERK the site T20\. .*T202 \['u', 'p'\]"),
        # Written as a pattern, the same reads were already refused, before any expansion.
        ("kc*amount(sub(Y187='p'))", "adds site 'Y187' to ERK with the one state 'p'"),
        ("kc*amount(sub(T20='p'))", "adds site 'T20' to ERK with the one state 'p'"),
        # A complex no row forms.
        ("kc*amount(ERK{!RAF})", r"`amount\(ERK\{!RAF\}\)`, but nothing in the model forms it"),
    ],
)
def test_an_amount_nothing_forms_is_refused_naming_what_to_read(rate, match):
    """A rate reading an amount the model never forms reads 0 throughout, and the rule it scales
    never ran: refused, as a regulator nothing forms is."""
    with pytest.raises(MechanismError, match=match):
        _read_at(rate)


@pytest.mark.parametrize("reduce", [True, False])
def test_an_amount_another_row_or_a_seed_forms_is_read(reduce):
    """The form the row itself makes, a site another row phosphorylates (which splits ERK into
    blocks when reduced), and a form `seeds` declares present all build."""
    other = (Phosphorylation(Agent("MEK"), Agent("ERK"), "Y", "187"), INDRA_DEFAULT, "q")
    p_erk = Agent("ERK", mods=[ModCondition("phosphorylation", "Y", "187")])
    _read_at("kc*amount(ERK{pT202})", reduce=reduce)
    _read_at("kc*amount(ERK{pY187})", other, reduce=reduce)
    _read_at("kc*amount(ERK{pY187})", seeds=[("pERK", p_erk, 1)], reduce=reduce)


# -- declared seeds (make_changes' `seeds`) ------------------------------------------
def _ia(sbml, sid):
    ia = sbml.getInitialAssignmentBySymbol(sid)
    return None if ia is None else libsbml.formulaToL3String(ia.getMath())


def test_a_declared_unit_pool_replaces_the_estimated_seed():
    """A population that starts at 1 is a unit normalisation, which reconcile fixes; seeded at an
    estimated `<monomer>_init` instead, each cost one k for nothing."""
    antimony, _ = PS.to_antimony(
        [(_PHOSPHO, INDRA_DEFAULT, "r1")],
        {"MEK": Agent("MEK", db_refs={"HGNC": "6840"})},
        seeds=[("pERK", Agent("ERK"), 1)],
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    params = {p.getId(): p.getValue() for p in sbml.getListOfParameters()}
    assert params["pERK_init"] == 1.0 and "ERK_init" not in params
    assert "MEK_init" in params  # an undeclared monomer is still seeded as before


def test_a_made_monomer_can_be_declared_present():
    """Effectors start empty because naive cells make them; a population present at the start
    despite being made must say so, and then it is present."""
    antimony, _ = PS.to_antimony(
        [(_TRANSITION, "mass_action", "r1")],
        {"effector": Agent("effector")},
        seeds=[("effector", Agent("effector"), 5)],
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert _ia(sbml, "effector") == "effector_init"
    assert sbml.getParameter("effector_init").getValue() == 5.0


def test_a_declared_start_is_the_state_the_agent_writes():
    """A species may start modified, or in each of several states: the start is the Agent's own
    pattern, every unstated site in its default state."""
    p_erk = Agent._from_json(
        {"name": "ERK", "mods": [{"mod_type": "phosphorylation", "residue": "T", "position": "185"}]}
    )
    antimony, _ = PS.to_antimony(
        [(_PHOSPHO, INDRA_DEFAULT, "r1")],
        {"pERK": p_erk},
        seeds=[("pERK", p_erk, 0.5), ("ERK", Agent("ERK"), 2)],
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    names = {sp.getId(): sp.getName() for sp in sbml.getListOfSpecies()}
    assert names["pERK"] == "ERK(T185='p')"
    assert _ia(sbml, "pERK") == "pERK_init"
    assert {_ia(sbml, sid) for sid in names} >= {"pERK_init", "ERK_init"}


def test_a_declared_complex_starts_bound():
    """A receptor-kinase complex that exists before any rule runs; the partner is built on the
    sites INDRA names after each other."""
    raf_ras = Agent("RAF", bound_conditions=[BoundCondition(Agent("RAS"))])
    antimony, _ = PS.to_antimony(
        [(Phosphorylation(raf_ras, Agent("MEK")), INDRA_DEFAULT, "r1")],
        {"RAF_RAS": raf_ras},
        seeds=[("RAF_RAS", raf_ras, 3)],
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert sbml.getSpecies("RAF_RAS").getName().count("._br_") == 1
    assert _ia(sbml, "RAF_RAS") == "RAF_RAS_init"


def test_a_declared_expression_names_parameters_the_table_fills():
    """A start at a condition column or at a shipped total: the names become parameters for the
    tables to fill, the placeholder goes."""
    antimony, _ = PS.to_antimony(
        [(_TRANSITION, "mass_action", "r1")],
        {"naive": Agent("naive")},
        seeds=[("naive", Agent("naive"), "pool*fold")],
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert _ia(sbml, "naive") == "pool * fold"
    ids = {p.getId() for p in sbml.getListOfParameters()}
    assert {"pool", "fold"} <= ids and "naive_init" not in ids


def test_two_seeds_of_one_species_are_refused_naming_both():
    """An unmodified site written out is its default state, so `ERK{-pT185}` starts what `ERK`
    starts; PySB's "Duplicate species" named neither the other seed nor the species."""
    u_erk = Agent("ERK", mods=[ModCondition("phosphorylation", "T", "185", False)])
    with pytest.raises(
        ModelUpdateError, match=r"seeds 'S0' and 'S1' both seed ERK\(T185='u'\)"
    ):
        PS.to_antimony(
            [(_PHOSPHO, INDRA_DEFAULT, "r1")], {},
            seeds=[("S0", Agent("ERK"), 1), ("S1", u_erk, 2)],
        )


def test_a_seed_named_as_another_molecule_is_refused():
    """Round thirty-two: its `MEK_init` met the one the server mints for MEK, PySB's duplicate."""
    with pytest.raises(ModelUpdateError, match=r"seed 'MEK' seeds ERK under the name of molecule"):
        PS.to_antimony([(_PHOSPHO, INDRA_DEFAULT, "r1")], {}, seeds=[("MEK", Agent("ERK"), 1)])


def test_a_seed_reading_a_readout_is_refused():
    """Round thirty-two: the readout is an assignment over the species the seed starts."""
    with pytest.raises(ModelUpdateError, match=r"seed 'ERK' starts at `pERK`, which reads `pERK`"):
        PS.to_antimony(
            [(_PHOSPHO, INDRA_DEFAULT, "r1")],
            {"pERK": Agent("ERK", mods=[ModCondition("phosphorylation", "T", "185")])},
            seeds=[("ERK", Agent("ERK"), "pERK")],
        )


def test_a_negative_seed_is_a_seed():
    """Round thirty-two: PySB's nonnegative parameter refused it with a crash; a voltage is one."""
    antimony, _ = PS.to_antimony([(_PHOSPHO, INDRA_DEFAULT, "r1")], {},
                                 seeds=[("ERK", Agent("ERK"), -2)])
    assert SbmlModel.from_antimony(antimony).sbml_model.getParameter("ERK_init").getValue() == -2


@pytest.mark.parametrize("name", ["EGF", "EGF-1"])
def test_an_input_declares_no_seed(name):
    """An input is held to its protocol; a seed for it would be overwritten at t=0."""
    egf = Agent(name)
    with pytest.raises(ModelUpdateError, match="is an input"):
        PS.to_antimony(
            [(Phosphorylation(egf, Agent("AKT")), INDRA_DEFAULT, "r1")],
            {"EGF": egf},
            inputs=(Input("EGF", "piecewise(EGF_0, time < 5, 0)", ("EGF_0",)),),
            seeds=[("EGF", egf, 1)],
        )


def test_a_declared_empty_seed_has_no_parameter():
    """A substrate every condition sets: an `_init` behind it, even a zero one, was an estimated
    row no condition left any effect to."""
    antimony, _ = PS.to_antimony(
        [(_TRANSITION, "mass_action", "r1")], {"naive": Agent("naive")},
        seeds=[("naive", Agent("naive"), 0)],
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert _ia(sbml, "naive") is None and sbml.getParameter("naive_init") is None
    assert sbml.getSpecies("naive").getInitialAmount() == 0.0


def test_what_rules_make_from_nothing_is_noted_as_starting_empty():
    """A kind made by zero-order synthesis started at 0 with nothing said. A seed declared at 0
    says it, and drops the note."""
    from indra.statements import IncreaseAmount

    rows = [(IncreaseAmount(None, Agent("EGFR")), INDRA_DEFAULT, "r1")]
    notes = []
    PS.to_antimony(rows, {}, notes=notes)
    assert len(notes) == 1 and "EGFR" in notes[0] and "`seeds`" in notes[0]
    notes = []
    PS.to_antimony(rows, {}, seeds=[("EGFR", Agent("EGFR"), 0)], notes=notes)
    assert notes == []


def test_a_start_location_chosen_among_several_is_noted():
    """With no cytoplasm among its locations, where a monomer started went unsaid; then each
    such monomer repeated the whole note."""
    from indra.statements import Translocation

    x, y = Agent("X"), Agent("Y")
    notes = []
    PS.to_antimony(
        [
            (Translocation(x, "nucleus", "mitochondria"), INDRA_DEFAULT, "r1"),
            (Translocation(x, "mitochondria", "nucleus"), INDRA_DEFAULT, "r2"),
            (Translocation(y, "mitochondria", "nucleus"), INDRA_DEFAULT, "r3"),
        ],
        {},
        notes=notes,
    )
    assert len(notes) == 1
    assert (
        ": X in mitochondria of ['mitochondria', 'nucleus']; "
        "Y in mitochondria of ['mitochondria', 'nucleus']."
    ) in notes[0]


def test_indra_padded_rules_build():
    """INDRA pads one-step Conversion and subject-driven amount rules with None for Kappa; the
    trace read every side as a complex and every such statement failed to build."""
    from indra.statements import Conversion, DecreaseAmount

    antimony, _ = PS.to_antimony(
        [
            (Conversion(None, [Agent("A")], [Agent("B")]), INDRA_DEFAULT, "r1"),
            (DecreaseAmount(Agent("C"), Agent("B")), INDRA_DEFAULT, "r2"),
        ],
        {"B": Agent("B"), "C": Agent("C")},
    )
    assert SbmlModel.from_antimony(antimony).sbml_model.getNumReactions() == 2


def test_complexes_that_grow_without_bound_are_refused():
    """Homo- and heterodimers of two kinds chain without end; BioNetGen expanded such a network
    until the client timed out."""
    from indra.statements import Complex

    rows = [
        (Complex([Agent("STAT5A"), Agent("STAT5A")]), "stated", "aa"),
        (Complex([Agent("STAT5A"), Agent("STAT5B")]), "stated", "ab"),
        (Complex([Agent("STAT5B"), Agent("STAT5B")]), "stated", "bb"),
    ]
    with pytest.raises(ModelUpdateError, match="grow without bound"):
        PS.to_antimony(rows, {"STAT5A": Agent("STAT5A"), "STAT5B": Agent("STAT5B")})


def test_trimers_assembled_from_free_partners_are_not_refused():
    """Lucarelli's three SMAD trimers, each assembled in one step from partners free of all
    others: their products close a cycle of bonds, but no rule binds a molecule already bound, so
    each complex is one trimer. Refused as chains that grow without bound (PEtabAgentBench#23).
    Linked by a dimer that binds whatever else its partners hold, they do chain, and still are."""
    from indra.statements import Complex

    def free(name, *of):
        return Agent(name, bound_conditions=[BoundCondition(Agent(o), False) for o in of])

    s2, s3, s4 = (
        lambda: free("SMAD2", "SMAD3", "SMAD4"),
        lambda: free("SMAD3", "SMAD2", "SMAD3", "SMAD4"),
        lambda: free("SMAD4", "SMAD2", "SMAD3", "SMAD4"),
    )
    rows = [
        (Complex([s2(), s3(), s3()]), "assembly", "k233"),
        (Complex([s2(), s3(), s4()]), "assembly", "k234"),
        (Complex([s2(), s4(), s4()]), "assembly", "k244"),
    ]
    antimony, _ = PS.to_antimony(rows, {"SMAD2": Agent("SMAD2")})
    assert SbmlModel.from_antimony(antimony).sbml_model.getNumReactions() == 3

    trimer = Complex([free("A", "B", "C"), free("B", "A", "C"), free("C", "A", "B")])
    linked = [(trimer, "assembly", "abc"), (Complex([Agent("B"), Agent("C")]), INDRA_DEFAULT, "bc")]
    with pytest.raises(ModelUpdateError, match=r"rows \['abc', 'bc'\] bind .* into chains"):
        PS.to_antimony(linked, {"A": Agent("A")})


def test_the_dimers_the_refusal_advises_are_not_refused():
    """The same three dimers, each partner free of its others where it binds: dimers only."""
    from indra.statements import Complex

    def free(name, of):
        return Agent(name, bound_conditions=[BoundCondition(Agent(of), False)])

    a, b = "STAT5A", "STAT5B"
    rows = [
        (Complex([free(a, b), free(a, b)]), "stated", "aa"),
        (Complex([free(a, a), free(b, b)]), "stated", "ab"),
        (Complex([free(b, a), free(b, a)]), "stated", "bb"),
    ]
    antimony, _ = PS.to_antimony(rows, {a: Agent(a), b: Agent(b)})
    assert "STAT5A" in antimony and "STAT5B" in antimony


# -- readout formulas (make_changes' `readouts` over `amounts`) ----------------------
def test_a_readout_formula_reads_other_entries_and_parameters():
    """A readout may be a ratio of two patterns scaled by a shipped constant; one pattern's
    amount cannot say it."""
    p_erk = Agent._from_json(
        {"name": "ERK", "mods": [{"mod_type": "phosphorylation", "residue": "T", "position": "185"}]}
    )
    antimony, _ = PS.to_antimony(
        [(_PHOSPHO, INDRA_DEFAULT, "r1")],
        {},
        formulas={"readout_ratio": "scale * pERK / tERK"},
        amounts={"pERK": p_erk, "tERK": Agent("ERK")},
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    rule = sbml.getAssignmentRuleByVariable("readout_ratio")
    assert libsbml.formulaToL3String(rule.getMath()) == "scale * pERK / tERK"
    assert sbml.getParameter("scale") is not None


def test_a_readout_formula_takes_pythons_power():
    """`(a*b*c)**3` was refused as no formula, libSBML's parser having only `^`; read as `^`, it
    binds and associates as Python's `**`."""
    p_erk = Agent._from_json(
        {"name": "ERK", "mods": [{"mod_type": "phosphorylation", "residue": "T", "position": "185"}]}
    )
    antimony, _ = PS.to_antimony(
        [(_PHOSPHO, INDRA_DEFAULT, "r1")],
        {},
        formulas={"readout_x": "-(pERK/tERK)**3 + tERK**2**-1"},
        amounts={"pERK": p_erk, "tERK": Agent("ERK")},
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    rule = sbml.getAssignmentRuleByVariable("readout_x")
    assert libsbml.formulaToL3String(rule.getMath()) == "-(pERK / tERK)^3 + tERK^(2^-1)"


def test_a_formula_reads_log_and_names_as_a_rate_does():
    """libSBML's defaults read `log` as log10, where a rate's is the natural log, and a parameter
    `Pi` (inorganic phosphate) as 3.14159, in a readout and a seed alike."""
    antimony, _ = PS.to_antimony(
        [(_TRANSITION, "mass_action", "r1")],
        {"naive": Agent("naive")},
        formulas={"readout_x": "Vmax*Pi/(Km + Pi)*log(naive) + log10(naive)"},
        seeds=[("naive", Agent("naive"), "Pi*Time")],
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    rule = sbml.getAssignmentRuleByVariable("readout_x")
    assert libsbml.formulaToL3String(rule.getMath()) == (
        "(Vmax * Pi / (Km + Pi)) * ln(naive) + log10(naive)"
    )
    assert "<pi/>" not in libsbml.writeMathMLToString(rule.getMath())
    assert _ia(sbml, "naive") == "Pi * Time"
    assert {"Pi", "Time", "Vmax", "Km"} <= {p.getId() for p in sbml.getListOfParameters()}


def test_a_constant_antimony_reserves_makes_no_parameter():
    """Read as a name, `True` became a parameter `True_`."""
    constants = ("True", "TRUE", "False", "FALSE")
    antimony, _ = PS.to_antimony(
        [(_TRANSITION, "mass_action", "r1")],
        {"naive": Agent("naive")},
        formulas={f"readout_{c}": f"piecewise(naive, {c}, 0)" for c in constants},
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    for c in constants:
        rule = sbml.getAssignmentRuleByVariable(f"readout_{c}")
        assert R._ast_names(rule.getMath()) == {"naive"}, c


_LOG_BASE = r"write the log of x to base b as `log\(x\)/"
_NO_FUNCTION = r"no function SBML has\. .* lower case"


@pytest.mark.parametrize(
    ("formula", "refusal"),
    [
        ("log(naive, 2)", _LOG_BASE),
        ("log(10, naive)", _LOG_BASE),
        ("log10(naive) + log(naive, 2)", _LOG_BASE),
        ("Exp(naive)", _NO_FUNCTION),
        ("1 + LOG10(naive)", _NO_FUNCTION),
        ("Piecewise(naive, naive > 1, 0)", _NO_FUNCTION),
        ("log2(naive)", _NO_FUNCTION),
        ("k*(naive", "seed 'naive' is no formula"),
    ],
)
def test_a_formula_sbml_reads_otherwise_or_lacks_is_refused(formula, refusal):
    """libSBML reads `log(x, 2)` as the log of 2 to base x, a rate as the log of x to base 2. A
    call SBML lacks was written into the model, whose reading back raised libSBML's bare error."""
    with pytest.raises(ModelUpdateError, match=refusal):
        PS._parse("seed 'naive'", formula)


@pytest.mark.parametrize(
    "given",
    [{"formulas": {"readout_x": "log2(k)"}}, {"seeds": [("naive", Agent("naive"), "log2(k)")]},
     # the notes read a seed before the model does
     {"seeds": [("naive", Agent("naive"), "log2(k")], "notes": [], "targets": frozenset({"k"})}],
)
def test_a_readout_and_a_seed_are_refused_by_name(given):
    with pytest.raises(ModelUpdateError, match="^(readout 'readout_x'|seed 'naive') "):
        PS.to_antimony([(_TRANSITION, "mass_action", "r1")], {"naive": Agent("naive")}, **given)


def test_a_readout_formula_reads_an_agent_only_through_amounts():
    """Naming an agent in a formula without declaring it in `amounts` made a parameter of that
    name, so the readout measured a fitted constant instead of the species (`readout_x := X`,
    `X` estimated at its bound)."""
    with pytest.raises(ModelUpdateError, match="only through `amounts`"):
        PS.to_antimony(
            [(_PHOSPHO, INDRA_DEFAULT, "r1")],
            {},
            formulas={"readout_total": "scale * ERK"},
        )


def test_a_readout_formula_names_a_new_symbol():
    """A readout's id that is also a species or an entity-map id would define one symbol twice."""
    with pytest.raises(ModelUpdateError, match="also names something else"):
        PS.to_antimony(
            [(_TRANSITION, "mass_action", "r1")],
            {"naive": Agent("naive")},
            formulas={"naive": "2 * naive"},
        )


def test_a_readout_formula_never_reads_the_readout():
    """`readout_x := readout_x * X` made a parameter of the readout's own name before the rule's,
    and libSBML failed on the duplicate id ("id must be unique")."""
    with pytest.raises(ModelUpdateError, match="'readout_total' = .* reads itself"):
        PS.to_antimony(
            [(_PHOSPHO, INDRA_DEFAULT, "r1")],
            {},
            formulas={"readout_total": "readout_total * tERK"},
            amounts={"tERK": Agent("ERK")},
        )


# -- entries written from the statement's own agents ---------------------------------
def _reactions(rows, entities):
    antimony, _ = PS.to_antimony(rows, entities)
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    names = {sp.getId(): sp.getName() for sp in sbml.getListOfSpecies()}
    return [
        (
            sorted(names[r.getSpecies()] for r in rx.getListOfReactants()),
            sorted(names[p.getSpecies()] for p in rx.getListOfProducts()),
        )
        for rx in sbml.getListOfReactions()
    ]


def test_a_default_conversion_feeds_a_row_that_reads_its_product():
    """INDRA made the product unphosphorylated, so `RAC1{pS1} -> Y` was refused as a rule that
    never fires, beside the row that forms `RAC1{pS1}`."""
    from indra.statements import Conversion

    active = Agent("RAC1", mods=[ModCondition("phosphorylation", "S", "1")])
    assert _reactions(
        [
            (Conversion(None, [Agent("X")], [active]), INDRA_DEFAULT, "v"),
            (Conversion(None, [active], [Agent("Y")]), INDRA_DEFAULT, "g"),
        ],
        {},
    ) == [(["X()"], ["RAC1(S1='p')"]), (["RAC1(S1='p')"], ["Y()"])]


def test_a_conversion_makes_its_products_in_the_states_they_write():
    """Two reactants into one stated product, a phosphorylation-and-dimerisation step, which
    INDRA's Conversion (one reactant) could not build."""
    from indra.statements import Conversion

    p_dimer = Agent._from_json(
        {"name": "D", "mods": [{"mod_type": "phosphorylation", "residue": "Y", "position": "1"}]}
    )
    (reaction,) = _reactions(
        [(Conversion(None, [Agent("A"), Agent("A")], [p_dimer]), "mass_action", "r1")],
        {"A": Agent("A"), "pD": p_dimer},
    )
    assert reaction == (["A()", "A()"], ["D(Y1='p')"])


def test_a_degradation_frees_the_partner_it_was_bound_to():
    """An internalised ligand is degraded and its receptor recycles."""
    from indra.statements import Complex, DecreaseAmount

    bound = Agent("L", bound_conditions=[BoundCondition(Agent("R"))])
    reactions = _reactions(
        [
            (Complex([Agent("L"), Agent("R")]), INDRA_DEFAULT, "bind"),
            (DecreaseAmount(None, bound), INDRA_DEFAULT, "deg"),
        ],
        {"R": Agent("R"), "L": Agent("L")},
    )
    released = [r for r in reactions if r[1] == ["R(l=None)"] and len(r[0]) == 1]
    assert released and "._br_" in released[0][0][0]


def test_a_population_renews_itself():
    """A population expands from itself; INDRA reads "X increases X" as nothing. The parent is
    the step's catalyst, which :mod:`reduction` makes its rate factor: one more at ``k·E``."""
    from indra.statements import IncreaseAmount

    antimony, _ = PS.to_antimony(
        [(IncreaseAmount(None, Agent("E")), "self_renewal", "r1")], {"E": Agent("E")}
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    (reaction,) = sbml.getListOfReactions()
    assert [r.getSpecies() for r in reaction.getListOfReactants()] == []
    assert [p.getSpecies() for p in reaction.getListOfProducts()] == ["E"]
    assert R.species_influence_graph(sbml)["E"] == {"E"}  # through the rate factor it reads


def test_a_modification_goes_on_without_an_enzyme():
    """Basal acetylations and phosphorylations have no named enzyme; `basal` existed only for
    removal."""
    from indra.statements import Acetylation

    reactions = _reactions(
        [(Acetylation(None, Agent("H4"), "K", "5"), "basal", "r1")], {"H4": Agent("H4")}
    )
    assert reactions == [(["H4(K5='n')"], ["H4(K5='y')"])]  # INDRA's acetylation states


def _p(name, residue="S", position="1", modified=True, **kwargs):
    return Agent._from_json(
        {
            "name": name,
            "mods": [
                {
                    "mod_type": "phosphorylation",
                    "residue": residue,
                    "position": position,
                    "is_modified": modified,
                }
            ],
            **kwargs,
        }
    )


def test_a_stated_complex_comes_apart_only_as_stated():
    """An internalised complex must not dissociate at the surface rate: the reverse reaction
    keeps the member's stated phospho-state, where INDRA's dissociates any complex."""
    from indra.statements import Complex

    reactions = _reactions(
        [
            (Phosphorylation(None, Agent("A"), "S", "1"), "basal", "p"),
            (Complex([_p("A"), Agent("B")]), "stated", "bind"),
        ],
        {"A": Agent("A"), "B": Agent("B")},
    )
    bindings = [r for r in reactions if len(r[0]) == 2 or len(r[1]) == 2]
    assert len(bindings) == 1  # only phospho-A binds, and only that complex dissociates
    assert any("S1='p'" in s for s in bindings[0][0] + bindings[0][1])


def test_an_assembly_joins_repeated_members_in_one_step():
    """An A + 2 B trimer forms in one irreversible step; INDRA's multi_way has one site per
    partner type and cannot hold the second B."""
    from indra.statements import Complex

    (reaction,) = _reactions(
        [(Complex([Agent("A"), Agent("B"), Agent("B")]), "assembly", "tri")],
        {"A": Agent("A"), "B": Agent("B")},
    )
    reactants, (product,) = reaction
    assert sorted(m.split("(")[0] for m in reactants) == ["A", "B", "B"]
    assert product.count("._br_") == 2


def test_a_nondepleting_ligand_occupies_without_being_used_up():
    """A ligand in excess: occupying its receptor leaves the free pool as it was, and vacating
    deletes only the bound copy."""
    from indra.statements import Complex

    reactions = _reactions(
        [(Complex([Agent("R"), Agent("L")]), "nondepleting", "occ")],
        {"R": Agent("R"), "L": Agent("L")},
    )
    occupy = next(r for r in reactions if len(r[0]) == 2)
    assert "L(r=None)" in occupy[0] and "L(r=None)" in occupy[1]
    vacate = next(r for r in reactions if len(r[0]) == 1)
    assert vacate[1] == ["R(l=None)"]


def test_a_degraded_receptor_takes_its_nondepleting_ligands_with_it():
    """The copy an occupied receptor holds never joins the free ligand."""
    from indra.statements import Complex, DecreaseAmount

    reactions = _reactions(
        [(Complex([Agent("R"), Agent("L")]), "nondepleting", "b"),
         (Complex([Agent("R"), Agent("M")]), "nondepleting", "c"),
         (DecreaseAmount(None, Agent("R")), "indra_default", "d")],
        {name: Agent(name) for name in "RLM"},
    )
    lost = [taken for taken, made in reactions if not made]
    assert sorted(len(species.split("._br_")) for (species,) in lost) == [1, 2, 2, 3]
    assert all(sum(s.startswith(f"{x}(r=None") for s in made)
               == sum(s.startswith(f"{x}(r=None") for s in taken)
               for taken, made in reactions for x in "LM")


def test_a_written_scheme_binding_a_copy_builds_what_the_library_entry_does():
    """`nondepleting`'s own text, written as another mechanism."""
    from indra.statements import Complex, DecreaseAmount
    from petab_mcp import schemes

    library = dict(M.REGISTRY)
    library["Complex", "excess"] = M.written(
        {"statement_type": "Complex", "policy": "excess", "parameters": ["kf", "kr"],
         "scheme": schemes.describe("Complex", "nondepleting", library)})
    rules = [[str(rx) for rx in PS.to_antimony(
        [(Complex([Agent("R"), Agent("L")]), policy, "b"),
         (DecreaseAmount(None, Agent("R")), "indra_default", "d")],
        {}, library)[0].splitlines() if "->" in rx] for policy in ("nondepleting", "excess")]
    assert rules[0] == rules[1]


def test_a_state_a_conversion_makes_beside_a_row_binding_it_is_taken_in_the_other():
    """BioNetGen refuses a molecule made short of a site (`X -> X{pS1}` beside `Y binds X`)."""
    from indra.statements import Complex, Conversion

    pS1 = Agent("X", mods=[ModCondition("phosphorylation", "S", "1")])
    reactions = _reactions(
        [(Conversion(None, [Agent("X")], [pS1]), "mass_action", "b"),
         (Complex([Agent("Y"), Agent("X")]), "indra_default", "a")],
        {"X": Agent("X"), "Y": Agent("Y")},
    )
    assert (["X(S1='u', y=None)"], ["X(S1='p', y=None)"]) in reactions


def test_a_processive_step_sets_every_listed_site():
    """A substrate goes from unmodified to modified at both of its sites in one step."""
    sub = Agent._from_json(
        {
            "name": "S",
            "mods": [
                {"mod_type": "phosphorylation", "residue": "S", "position": "1", "is_modified": False},
                {"mod_type": "phosphorylation", "residue": "S", "position": "2", "is_modified": False},
            ],
        }
    )
    reactions = _reactions(
        [(Phosphorylation(Agent("K"), sub, "S", "1"), "processive", "pp")],
        {"S": Agent("S"), "K": Agent("K")},
    )
    (reaction,) = reactions
    assert any("S1='p'" in s and "S2='p'" in s for s in reaction[1])


def test_a_dissociative_removal_dissolves_the_complexes_it_was_in():
    """A phosphatase releases a complex's members as it dephosphorylates the one it binds."""
    from indra.statements import Complex, Dephosphorylation

    reactions = _reactions(
        [
            (Phosphorylation(None, Agent("A"), "S", "1"), "basal", "p"),
            (Complex([_p("A"), Agent("B")]), "assembly", "dimer"),
            (Dephosphorylation(None, Agent("A"), "S", "1"), "dissociative", "dp"),
        ],
        {"A": Agent("A"), "B": Agent("B")},
    )
    released = [r for r in reactions if len(r[0]) == 1 and len(r[1]) == 2]
    assert released and any("S1='u'" in s for s in released[0][1])


def test_a_shared_rate_named_by_a_start_is_not_a_unit_pool():
    """A receptor total that is both a rate constant several rows share and the receptor's start;
    minted at 1.0 by the binding, reconcile read it as a unit normalisation and fixed it."""
    antimony, _ = PS.to_antimony(
        [(_TRANSITION, "mass_action", "r1", {"k": "total"})],
        {"naive": Agent("naive")},
        seeds=[("naive", Agent("naive"), "total")],
    )
    sbml = SbmlModel.from_antimony(antimony).sbml_model
    assert sbml.getParameter("total").getValue() != 1.0


def test_a_protein_is_made_in_the_state_it_is_written():
    """A protein made in the state (here a location) it is measured in; INDRA's IncreaseAmount
    makes the base state."""
    from indra.statements import IncreaseAmount

    nuclear = Agent("P", location="nucleus")
    reactions = _reactions(
        [
            (IncreaseAmount(None, nuclear), "mass_action", "syn"),
            (Translocation(Agent("P"), "nucleus", "cytoplasm"), INDRA_DEFAULT, "out"),
        ],
        {"P": Agent("P")},
    )
    assert ([], ["P(loc='nucleus')"]) in reactions


def _odes(antimony: str) -> dict[str, sympy.Expr]:
    """Each species' ODE over the species' names, without their free binding sites."""
    sbml = SbmlModel.from_antimony(antimony).sbml_model

    def name(species) -> str:
        monomer, _, sites = species.getName().partition("(")
        kept = [s for s in sites.rstrip(")").split(", ") if s and not s.endswith("=None")]
        return f"{monomer}({', '.join(kept)})"

    symbols = {sp.getId(): sympy.Symbol(name(sp)) for sp in sbml.getListOfSpecies()}
    ids = {sp.getId(): sympy.Symbol(sp.getId()) for sp in sbml.getListOfSpecies()}

    def parse(math) -> sympy.Expr:
        return sympy.sympify(libsbml.formulaToL3String(math), locals=ids)

    rules = {sympy.Symbol(r.getVariable()): parse(r.getMath()) for r in sbml.getListOfRules()}

    def read(math) -> sympy.Expr:
        expr = parse(math)
        while expr.free_symbols & set(rules):
            expr = expr.subs(rules)
        return expr.subs({ids[k]: v for k, v in symbols.items()})

    odes: dict[str, sympy.Expr] = {}
    for rx in sbml.getListOfReactions():
        rate = read(rx.getKineticLaw().getMath())
        for refs, sign in ((rx.getListOfReactants(), -1), (rx.getListOfProducts(), 1)):
            for ref in refs:
                key = str(symbols[ref.getSpecies()])
                odes[key] = odes.get(key, 0) + sign * ref.getStoichiometry() * rate
    return {k: sympy.simplify(v) for k, v in odes.items() if sympy.simplify(v) != 0}


def test_an_inhibitor_joined_to_its_row_builds_the_modifier_odes():
    """PEtab-MCP#122: fiedler's sorafenib factor, now "sorafenib inhibits RAF" joined to "RAF
    phosphorylates MEK", builds the ODEs main's modifier route built for the row that named
    sorafenib only in its modifier (cdc68cc): `k3*K_2/(K_2 + sorafenib)` times RAF{pS338} and MEK,
    sorafenib held to its condition. RAF, folded out of the rule, is read in the rate."""
    library = dict(M.REGISTRY)
    library[("Inhibition+Phosphorylation", "divisive_inhibition")] = M.written(
        {
            "statement_type": "Inhibition+Phosphorylation",
            "policy": "divisive_inhibition",
            "scheme": "enz() + sub(mod_1='off') >> enz() + sub(mod_1='on') @ "
                      "k*Ki/(Ki + amount(subj))",
            "parameters": ["k", "Ki"],
        },
    )
    raf = Agent("RAF", mods=[ModCondition("phosphorylation", "S", "338")])
    rows = [
        (Phosphorylation(None, Agent("RAF"), "S", "338"), "basal", "r1", {"k": "k1"}),
        (Inhibition(Agent("sorafenib"), Agent("RAF"), "kinase"), "divisive_inhibition", "s",
         {"k": "k3", "Ki": "K_2"}, "s+r3"),
        (Phosphorylation(raf, Agent("MEK"), "S", "217"), "divisive_inhibition", "r3",
         {"k": "k3", "Ki": "K_2"}, "s+r3"),
    ]
    antimony, _ = PS.to_antimony(
        rows, {"sorafenib": Agent("sorafenib")}, library, targets=frozenset({"sorafenib"})
    )
    k1, k3, K_2, sorafenib, raf_u, raf_p, mek_u = map(
        sympy.Symbol,
        ["k1", "k3", "K_2", "sorafenib()", "RAF(S338='u')", "RAF(S338='p')", "MEK(S217='u')"],
    )
    step = k3 * K_2 / (K_2 + sorafenib) * raf_p * mek_u
    expected = {
        "RAF(S338='u')": -k1 * raf_u,
        "RAF(S338='p')": k1 * raf_u,
        "MEK(S217='u')": -step,
        "MEK(S217='p')": step,
    }
    odes = _odes(antimony)
    assert set(odes) == set(expected)
    assert all(sympy.simplify(odes[k] - v) == 0 for k, v in expected.items()), odes


@pytest.mark.parametrize(
    "rate",
    [
        "k*Ki/(Ki + amount(subj))",  # inhibited, so reversed from activated
        "(k + Ki*amount(subj))/(1 + amount(subj))",  # signed neither way
    ],
)
def test_the_kind_a_rate_records_leaves_the_odes_as_they_are(rate):
    """Recording an input as the kind its rate shows reads the model, never changes it: the chain
    builds the same ODEs whichever kind its row implies."""
    library = dict(M.REGISTRY)
    for cls in (Inhibition, Activation):
        stype = f"{cls.__name__}+PopulationTransition"
        library[(stype, "fold")] = M.written(
            {"statement_type": stype, "policy": "fold", "parameters": ["k", "Ki"],
             "scheme": f"obj() >> target() @ {rate}"},
        )
    active = PopulationTransition(
        Agent("naive", activity=ActivityCondition("activity", True)), Agent("effector"))
    odes = [
        _odes(PS.to_antimony(
            [(cls(Agent("drug"), Agent("naive")), "fold", "d", None, "d+r1"),
             (active, "fold", "r1", None, "d+r1")], {}, library
        )[0])
        for cls in (Inhibition, Activation)
    ]
    assert odes[0] == odes[1]


def test_a_written_rate_leaves_no_unread_rules():
    """The amounts a written rate reads are inlined into it; the observable rules PySB also
    exports for them were read by nothing."""
    library = dict(M.REGISTRY)
    library[("PopulationTransition", "sat")] = M.written(
        {
            "statement_type": "PopulationTransition",
            "policy": "sat",
            "scheme": "source() >> target() @ vmax / (K + amount(source))",
            "parameters": ["vmax", "K"],
        },
    )
    antimony, _ = PS.to_antimony([(_TRANSITION, "sat", "r1")], {"naive": Agent("naive")}, library)
    assert "__obs" not in antimony


def test_a_reader_and_writer_naming_a_site_apart_are_told_so_not_to_seed():
    """`at Y1068` puts 'p' on `Y1068` and `E{p}` reads `phospho`, so the eraser never fired; the
    refusal said to declare it in `seeds`, which failed again (fujita, all 3 runs, #193)."""
    rows = [
        (Phosphorylation(Agent("K"), Agent("E"), "Y", "1068"), INDRA_DEFAULT, "w"),
        (
            Dephosphorylation(
                Agent("P"), Agent("E", mods=[ModCondition("phosphorylation")])
            ),
            INDRA_DEFAULT,
            "e",
        ),
    ]
    with pytest.raises(ModelUpdateError, match=r"rows \['w'\] put 'p' on its site `Y1068`") as exc:
        PS.to_antimony(rows, {})
    assert "Name the same residue and position in both" in str(exc.value)
    assert "declare it in `seeds`" not in str(exc.value)


def test_a_readout_and_its_writer_naming_a_site_apart_are_told_both_sites():
    """A readout reading `Y1068` beside a row writing `phospho` was told only that it read no
    species, with neither site's naming (12 refusals in 11 runs of gemot round 5, #251)."""
    rows = [(Phosphorylation(Agent("K"), Agent("E")), INDRA_DEFAULT, "w")]
    entities = {"pE": Agent("E", mods=[ModCondition("phosphorylation", "Y", "1068")])}
    with pytest.raises(ModelUpdateError, match=r"Readout 'pE' reads E's site `Y1068`, named by "
                       r"residue, as 'p', which nothing puts there, while rows \['w'\] put 'p' on "
                       r"its site `phospho`, named with no residue"):
        PS.to_antimony(rows, entities)
