"""The content-free initial model a problem that ships WITHOUT one is seeded with.

The empty ``model model / end`` skeleton a model-less problem used to start from is not a
neutral placeholder: it is a broken PEtab problem whose observables reference entities nothing
defines, and AMICI's SBML import SEGFAULTS on it — a process kill no caller can catch. Every
downstream path had to be guarded against reaching it, and v0 could not be restored at all.

Seeding removes the state instead of guarding it: v0 becomes a valid, simulatable, restorable
version that carries no mechanism. These tests pin the two halves that makes true — the seed is
VALID (it lints, it declares what the fixed tables name) and it is CONTENT-FREE (no dynamics, so
``model_authored`` stays false and the shipped parameter table is untouched).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import libsbml
import pytest

from petab_mcp import reconcile as R
from petab_mcp.errors import ValidationError
from petab_mcp.references import StubReferenceResolver
from petab_mcp.session import PetabSession
from petab_mcp.validation import validate_problem
from conftest import with_empty_sbml

DATA_DIR = Path(__file__).parent / "data" / "toy_v2"


def _model_less_problem(tmp_path: Path) -> Path:
    """A copy of the toy problem whose SBML is EMPTY and which ships no ``model.ant``."""
    work = tmp_path / "empty"
    work.mkdir(parents=True)
    for name in ("problem.yaml", "measurements.tsv", "observables.tsv", "parameters.tsv"):
        shutil.copy(DATA_DIR / name, work / name)
    with_empty_sbml(work / "problem.yaml")
    return work / "problem.yaml"


@pytest.fixture
def seeded(tmp_path):
    return PetabSession(
        str(_model_less_problem(tmp_path)),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
    )


# -- what the seed declares ---------------------------------------------------


def test_the_seed_declares_the_symbols_the_fixed_tables_name(seeded):
    """One species per identifier the observable formulas reference — and nothing else. The toy's
    only observable is `obs_B: B`, and its `sigma_B` already has a parameter row, so `B` is the
    whole seed."""
    assert R.species_ids(seeded.model.sbml_model) == {"B"}


def test_the_seed_has_no_dynamics_so_nothing_reads_as_authored(seeded):
    """Content-free means no reactions and no rules: there IS a model (so AMICI is safe) but no
    mechanism (so the model-less contract is unchanged)."""
    sm = seeded.model.sbml_model
    assert sm.getNumReactions() == 0
    assert sm.getNumRules() == 0
    assert seeded.has_model() is True  # something to hand AMICI
    assert seeded.model_authored() is False  # ...but nothing authored
    assert seeded.describe()["model_authored"] is False


def test_the_seed_is_a_valid_petab_problem(seeded):
    """The whole point: v0 LINTS — under the SAME rules every edit is held to, with no exemption.
    A seed that only validated against a relaxed check would just relocate the crash: the next
    parameters-only edit re-validates the working model in full and would fail on it."""
    report = validate_problem(seeded.problem)
    assert report["valid"], report["issues"]


def test_a_function_name_never_becomes_a_species(tmp_path):
    """`log10(B)` names ONE entity, not two. A regex scan of the formula would declare a species
    called `log10`; the seed parses the formula instead (reconcile.formula_identifiers)."""
    yaml_path = _model_less_problem(tmp_path)
    obs = yaml_path.parent / "observables.tsv"
    obs.write_text(obs.read_text().replace("\tB\t", "\tlog10(B)\t"), encoding="utf-8")
    session = PetabSession(
        str(yaml_path), provenance_dir=str(tmp_path / "prov"), resolver=StubReferenceResolver()
    )
    assert R.species_ids(session.model.sbml_model) == {"B"}


# -- what the seed must NOT disturb -------------------------------------------


def test_the_seed_declares_no_parameters_of_its_own(seeded):
    """The seed is species and nothing else. It used to declare every parameter-table row the
    fixed tables did not already resolve, purely so petab would not lint them as "extraneous" —
    which put a pile of parameters the caller never authored into `get_model`, reading as
    structure the seed does not have."""
    sm = seeded.model.sbml_model
    declared = {sm.getParameter(i).getId() for i in range(sm.getNumParameters())}
    assert declared == set()  # not even a `<species>_init`: see the test of the seed's ICs below


def test_shipped_fixed_constants_are_still_protected(seeded):
    """`protected_fixed_parameter_ids` reads the SHIPPED table, not v0 — otherwise seeding v0
    (which reconciles it) could quietly empty the set that guards shipped constants."""
    shipped = {str(p) for p in seeded.shipped_parameter_df.index}
    assert {"k1", "k2", "sigma_B", "A_init", "B_init"} <= shipped
    # sigma_B is a noise sigma and *_init are initial conditions, so all three are excluded by
    # design; what matters is that the derivation ran off a table that still had them.
    assert seeded.protected_fixed_parameter_ids() == set()


# -- the seed is working state, not a version ---------------------------------


def test_the_seed_is_working_state_not_a_version(seeded):
    """The seed is valid and simulatable from construction, but it is not a version."""
    assert seeded.provenance.current_version == -1
    assert seeded.provenance.list_versions() == []
    assert seeded.has_model() is True
    assert seeded.model_authored() is False
    assert "B" in seeded.model.to_antimony()


def test_a_model_with_no_dynamics_is_refused(seeded):
    """The other half of the invariant: `make_changes` cannot commit its way BACK to a
    mechanism-less model, so `model_authored` only ever goes false -> true."""
    from petab_mcp import operations as O

    with pytest.raises(ValidationError) as exc:
        O.set_model(
            seeded,
            "model m\n  species B;\n  B = 0;\nend",
            justification="declare B but no reaction",
        )
    assert "no DYNAMICS" in str(exc.value)
    assert seeded.model_authored() is False  # and the working model is untouched


def test_a_shipped_model_of_rate_ruled_variables_is_not_seeded_over(tmp_path):
    """A model whose states are rate-ruled variables declares no species and no reaction. It is a
    model all the same: the session keeps its rule rather than replacing it with the seed, and
    mints only the placeholder that keeps it importable."""
    yaml_path = _model_less_problem(tmp_path)
    (yaml_path.parent / "model.ant").write_text(
        "model ruled\n  B' = k1 - k2*B;\n  B = 0;\n  k1 = 0.5;\n  k2 = 0.1;\nend\n",
        encoding="utf-8",
    )
    session = PetabSession(
        str(yaml_path), provenance_dir=str(tmp_path / "prov"), resolver=StubReferenceResolver()
    )
    sm = session.model.sbml_model
    assert sm.getNumRules() == 1 and sm.getRule(0).getVariable() == "B"
    assert R.species_ids(sm) == {R.PLACEHOLDER_SPECIES}
    assert session.has_model() is True
    assert session.model_authored() is True


def test_a_petab_placeholder_never_becomes_a_species(tmp_path):
    """`observableParameter1_<obsId>` is substituted from the measurement table at import; it is
    not an entity, and whatever it resolves to already has a parameter row. Declaring it would
    invent a state the real model never has."""
    yaml_path = _model_less_problem(tmp_path)
    obs = yaml_path.parent / "observables.tsv"
    obs.write_text(
        "observableId\tobservableFormula\tobservablePlaceholders\tnoiseFormula\n"
        "obs_B\tobservableParameter1_obs_B * B\tobservableParameter1_obs_B\tsigma_B\n",
        encoding="utf-8",
    )
    meas = yaml_path.parent / "measurements.tsv"
    lines = meas.read_text().splitlines()
    header = lines[0] + "\tobservableParameters"
    rows = [f"{ln}\t1.0" for ln in lines[1:] if ln.strip()]
    meas.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")

    session = PetabSession(
        str(yaml_path), provenance_dir=str(tmp_path / "prov"), resolver=StubReferenceResolver()
    )
    assert R.species_ids(session.model.sbml_model) == {"B"}


def test_the_seed_survives_a_parameters_only_edit(tmp_path, add_condition):
    """The seed is not just valid AT GENERATION — it stays valid under the full check every edit
    re-runs. A bounds edit made while the seed is still the working model re-validates it, so a
    seed that only passed a relaxed check would fail the caller's very first parameter change
    (and again after `restore_version(0)`). Uses a problem WITH a condition target, which is the
    case that breaks: the seed declares the target so petab lints, but has no mechanism to
    consume it."""
    from petab_mcp import operations as O

    yaml_path = _model_less_problem(tmp_path)
    add_condition(yaml_path, "S", 2.0)

    session = PetabSession(
        str(yaml_path), provenance_dir=str(tmp_path / "prov"), resolver=StubReferenceResolver()
    )
    assert "S" in R.species_ids(session.model.sbml_model)
    assert validate_problem(session.problem)["valid"]

    res = O.change_parameters(
        session,
        [{"parameter_id": "sigma_B", "lower_bound": 1e-3, "upper_bound": 1.0}],
        justification="tighten the noise box before authoring",
    )
    assert res["applied"] is True


# -- which ids can actually be declared ---------------------------------------


@pytest.mark.parametrize("sid", ["lambda", "Pi", "Time"])
def test_a_legal_id_another_language_reserves_is_still_seeded(tmp_path, sid):
    """`lambda` is a perfectly good SBML/Antimony id. The filter used to be
    `keyword.iskeyword` — the wrong language's reserved list — so an observable naming it made
    the seed omit the species, fail to lint, and silently fall back to the broken skeleton.
    `Pi` and `Time` libSBML reads as its constants unless told: the problem did not open."""
    yaml_path = _model_less_problem(tmp_path)
    obs = yaml_path.parent / "observables.tsv"
    obs.write_text(obs.read_text().replace("\tB\t", f"\t{sid}\t"), encoding="utf-8")
    params = yaml_path.parent / "parameters.tsv"
    params.write_text(params.read_text().replace("\nB_init\t", f"\n{sid}_init\t"), encoding="utf-8")

    session = PetabSession(
        str(yaml_path), provenance_dir=str(tmp_path / "prov"), resolver=StubReferenceResolver()
    )
    assert R.species_ids(session.model.sbml_model) == {sid}
    assert validate_problem(session.problem)["valid"]


def test_the_reserved_word_list_matches_libantimony():
    """`_ANTIMONY_RESERVED` was derived by probing libantimony, not read off a spec, so it is
    pinned against libantimony here: a release that adds or drops a grammar keyword shows up as a
    failure rather than as a seed that silently drops a species (too strict) or emits Antimony
    that will not parse (too loose).

    The MathML constants (`time`, `pi`, ...) are deliberately absent from that set —
    `_declarable_id` asks libSBML about those — so the check is on the COMBINED verdict."""
    import antimony

    def _antimony_accepts(sid: str) -> bool:
        antimony.clearPreviousLoads()
        if antimony.loadAntimonyString(f"model probe\n  species {sid};\n  {sid} = 0;\nend") < 0:
            return False
        sbml = antimony.getSBMLString(antimony.getMainModuleName())
        model = libsbml.readSBMLFromString(sbml).getModel()
        return [model.getSpecies(i).getId() for i in range(model.getNumSpecies())] == [sid]

    probes = sorted(
        R._ANTIMONY_RESERVED
        # MathML reserved constants: libSBML's job, not the list's.
        | {"time", "pi", "avogadro", "exponentiale", "true", "false", "inf", "nan"}
        | {"TRUE", "True", "FALSE", "False", "INF", "NAN", "NaN"}
        # ...and ids that must stay usable, including the one the old filter wrongly rejected.
        | {"B", "S_dose", "lambda", "encodes", "identity", "part", "default", "x2"}
        | {"Pi", "Time", "Avogadro", "Inf"}
    )
    disagree = [sid for sid in probes if R._declarable_id(sid) != _antimony_accepts(sid)]
    assert not disagree, f"filter disagrees with libantimony on: {disagree}"


# -- lint noise ----------------------------------------------------------------


def test_design_only_lint_warnings_never_reach_the_caller(seeded):
    """petab warns about a condition or experiment no measurement uses — a statement about the
    FIXED design (a problem may ship held-out pulses in its condition table), which no call can
    change. Promoting it would put a fixed, unactionable string on the warnings of EVERY
    make_changes result."""
    import pandas as pd

    seeded.problem.condition_df = pd.DataFrame(
        {"conditionId": ["c_unused"], "targetId": ["B"], "targetValue": [1.0]}
    )
    seeded.problem.experiment_df = pd.DataFrame(
        {"experimentId": ["e_unused"], "time": [0.0], "conditionId": ["c_unused"]}
    )
    lint = {i.task for i in seeded.problem.to_petab().validate()}
    assert "CheckUnusedExperiments" in lint  # petab does warn...
    report = validate_problem(seeded.problem)
    assert report["n_warnings"] == 0, report["issues"]  # ...and the caller never sees it


# -- the seed is reconciled like any other model -------------------------------


def test_the_seed_mints_no_initial_condition_and_a_model_built_on_it_estimates_one(tmp_path):
    """REGRESSION #281: the seed's reconcile minted an estimated `<species>_init` per placeholder,
    so `free_parameters` and `get_parameters` named the seed's species before any model existed.
    The seed's species keep their declared POSITIVE value instead, so a model built on the seed's
    text gets its `B_init` minted then, estimated: at 0 (or 1) the convention would hold it FIXED,
    the trap of #90 on the very species the caller is about to build a mechanism around."""
    from petab.v2.C import ESTIMATE
    from petab_mcp import operations as O
    from petab_mcp.problem import LOG10, PARAMETER_SCALE

    yaml_path = _model_less_problem(tmp_path)
    # Ship no IC rows, so only a reconcile could add one.
    params = yaml_path.parent / "parameters.tsv"
    kept = [ln for ln in params.read_text().splitlines() if not ln.startswith(("A_init", "B_init"))]
    params.write_text("\n".join(kept) + "\n", encoding="utf-8")

    session = PetabSession(
        str(yaml_path), provenance_dir=str(tmp_path / "prov"), resolver=StubReferenceResolver()
    )
    assert "B_init" not in session.problem.parameter_df.index
    assert session.describe()["free_parameters"] == []

    seed, _, _ = session.model.to_antimony().rpartition("end")
    O.set_model(session, seed + "  k = 0.5;\n  r1: B => ; k * B;\nend", justification="decay")
    pdf = session.problem.parameter_df
    assert int(pdf.loc["B_init", ESTIMATE]) == 1  # ...ESTIMATED, not frozen
    assert pdf.loc["B_init", PARAMETER_SCALE] == LOG10


def test_a_shipped_row_comes_back_as_the_problem_defined_it(tmp_path):
    """The seed declares no mechanism, so every kinetic / initial-condition row a model-less
    problem ships is pruned at v0. That is only safe because re-declaring the parameter RESTORES
    the shipped row — bounds, scale and estimate — rather than minting defaults, so the candidate
    and the reference are fit over the same box. Empty prior columns are not part of the row: a
    problem that states a prior is refused at load, so the table does not carry them at all."""
    from petab_mcp import operations as O

    yaml_path = _model_less_problem(tmp_path)
    params = yaml_path.parent / "parameters.tsv"
    # k1 ships a distinctive box and empty prior columns; the box must come back, the columns not.
    rows = params.read_text().rstrip().splitlines()
    header = rows[0] + "\tpriorDistribution\tpriorParameters"
    body = [r + "\t\t" for r in rows[1:]]
    params.write_text("\n".join([header, *body]) + "\n", encoding="utf-8")

    session = PetabSession(
        str(yaml_path), provenance_dir=str(tmp_path / "prov"), resolver=StubReferenceResolver()
    )
    assert "k1" not in session.problem.parameter_df.index  # pruned: the seed has no mechanism

    O.set_model(
        session,
        "model m\n  species B;\n  B = 1;\n  k1 = 0.5;\n  r1: B => ; k1 * B;\nend",
        justification="author a mechanism that uses the shipped k1",
    )
    row = session.problem.parameter_df.loc["k1"]
    assert float(row["lowerBound"]) == 1e-4  # the SHIPPED box, not _default_bounds
    assert float(row["upperBound"]) == 100.0
    assert "priorDistribution" not in session.problem.parameter_df.columns  # never carried


def test_a_pruned_shipped_parameter_is_still_shown_to_the_caller(seeded):
    """Pruning a shipped row must not HIDE it. `k1`/`k2` are parameters the problem HANDED the
    caller — at v0 they have no row (the seed authors no mechanism to use them), but a caller
    that cannot see them cannot know what it is meant to build on. They come back from
    `get_parameters` flagged `in_model: false`, carrying the values the problem gave them, and
    the rows the model DOES declare are flagged `in_model: true`."""
    from petab_mcp import parameters as P

    records = P.parameters_to_records(seeded.problem, shipped=seeded.shipped_parameter_df)
    by_id = {r["parameterId"]: r for r in records}

    assert {"k1", "k2"} <= set(by_id)  # visible...
    assert "k1" not in seeded.problem.parameter_df.index  # ...but not in the live table
    assert by_id["k1"]["in_model"] is False
    assert by_id["k1"]["role"] == "constant"  # classified even without a row
    assert by_id["k1"]["status"] == "estimated"  # ...and it restates the shipped estimate flag
    assert float(by_id["k1"]["lowerBound"]) == 1e-4  # the values the PROBLEM defined
    assert float(by_id["k1"]["upperBound"]) == 100.0

    assert by_id["sigma_B"]["in_model"] is True  # used by the fixed noise formula: kept
    assert by_id["B_init"]["in_model"] is False  # the seed's species get no parametric IC


def test_a_re_declared_parameter_stops_being_flagged_absent(tmp_path):
    """`in_model` tracks the live table, so authoring a mechanism that uses `k1` flips it — the
    caller sees the same id move from "shipped, unused" to "in your model"."""
    from petab_mcp import operations as O
    from petab_mcp import parameters as P

    session = PetabSession(
        str(_model_less_problem(tmp_path)),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
    )
    O.set_model(
        session,
        "model m\n  species B;\n  B = 1;\n  k1 = 0.5;\n  r1: B => ; k1 * B;\nend",
        justification="use the shipped k1",
    )

    by_id = {
        r["parameterId"]: r
        for r in P.parameters_to_records(session.problem, shipped=session.shipped_parameter_df)
    }
    assert by_id["k1"]["in_model"] is True
    assert by_id["k1"]["role"] == "kinetic"  # now it IS a rate constant
    assert by_id["k2"]["in_model"] is False  # still unused
    assert sum(1 for r in by_id.values() if r["parameterId"] == "k1") == 1  # not duplicated


def test_a_problem_with_no_declarable_entity_refuses_to_construct(tmp_path):
    """The invariant is ENFORCED, not assumed. A seed can lint perfectly and still declare no
    SPECIES — an observable formula that is a bare constant names no entity — which lands right
    back in the empty state the guards used to cover. Nothing downstream would notice until
    AMICI segfaulted, so construction refuses."""
    yaml_path = _model_less_problem(tmp_path)
    (yaml_path.parent / "observables.tsv").write_text(
        "observableId\tobservableFormula\tnoiseFormula\nobs_B\t1.0\tsigma_B\n", encoding="utf-8"
    )

    with pytest.raises(ValidationError, match="nothing that could be declared"):
        PetabSession(
            str(yaml_path), provenance_dir=str(tmp_path / "prov"), resolver=StubReferenceResolver()
        )


#: The toy's conversion A <-> B written as rate rules on PARAMETERS: no species, no reactions.
RULES_ONLY_ANT = """model conversion_reaction
  A' = -k1 * A + k2 * B;
  B' = k1 * A - k2 * B;
  A = A_init;
  B = B_init;
  A_init = 1.0;
  B_init = 0.0;
  k1 = 0.5;
  k2 = 0.1;
end
"""


def rules_only_problem(tmp_path: Path) -> Path:
    """A copy of the toy whose shipped ``model.ant`` holds its states as rate-rule parameters."""
    work = tmp_path / "rules_only"
    shutil.copytree(DATA_DIR, work)
    (work / "model.ant").write_text(RULES_ONLY_ANT, encoding="utf-8")
    return work / "problem.yaml"


def test_a_shipped_model_of_rate_rules_alone_is_kept_not_seeded_over(tmp_path):
    """A model whose every state is a parameter driven by a rate rule has no species and no
    reaction, and `has_model` counts only those. The session read such a delivery as model-less
    and replaced it with the content-free seed, so the judge scored nothing ("no model built") for
    a valid problem the agent had fitted. It is kept, with the placeholder species carrying the
    one-species invariant."""
    session = PetabSession(
        str(rules_only_problem(tmp_path)),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
    )
    sm = session.model.sbml_model
    assert sorted(sm.getRule(i).getVariable() for i in range(sm.getNumRules())) == ["A", "B"]
    assert R.species_ids(sm) == {R.PLACEHOLDER_SPECIES}
    assert session.model_authored() is True
    assert session.describe()["model_authored"] is True
    report = validate_problem(session.problem)
    assert report["valid"], report["issues"]
