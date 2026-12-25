"""Shared test fixtures and AMICI/SWIG discovery for the test session."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).parent / "data" / "toy_v2"
YAML_PATH = DATA_DIR / "problem.yaml"


def pytest_configure(config):  # noqa: D401 - pytest hook
    # The server package already owns this (AMICI compiles a C++ model per structure and needs
    # the SWIG the wheel was built against). It used to be copy-pasted here as a third identical
    # implementation; call the shipped one instead.
    from petab_mcp.engine import _ensure_swig_on_path

    _ensure_swig_on_path()


def confirmed(call):
    """``call()``, a ``make_changes``, sent again where it was refused as an implicit base off the
    best (PEtab-MCP#330), as an agent that means HEAD does. Whether a fit leaves HEAD the best
    depends on its random starts, so a test that commits in sequence cannot know."""
    out = call()
    return call() if out.get("error_cause") == "implicit_base" else out


@pytest.fixture
def yaml_path() -> str:
    return str(YAML_PATH)


def rows_with_bindings(pairs, library) -> list[dict]:
    """``pairs`` of a `statements` row (its line in the notation, or its JSON) and its binding,
    given apart as `make_changes` takes them and joined as it joins them
    (:func:`petab_mcp.operations.bound_rows`): the rows a build reads."""
    from petab_mcp.operations import bound_rows

    def prefix(row) -> str:
        return row.split(":", 1)[0].strip() if isinstance(row, str) else row["prefix"]

    return bound_rows([row for row, _ in pairs], {prefix(r): b for r, b in pairs}, library)


# The shipped toy model (tests/data/toy_v2/model.ant). Structural edits in tests are made by
# re-authoring this base (via ``set_model``) with extra reaction lines spliced in.
_TOY_BASE_MODEL = """model conversion_reaction
  compartment compartment_ = 1;
  species A in compartment_;
  species B in compartment_;
  A = A_init;
  B = B_init;
  A_init = 1.0;
  B_init = 0.0;
  k1 = 0.5;
  k2 = 0.1;
  r1: A => B; k1 * A;
  r2: B => A; k2 * B;
{extra}end
"""


@pytest.fixture
def reauthor_toy():
    """Return a helper that re-authors the toy model with ``extra_reactions`` (Antimony lines)
    spliced in via ``set_model`` and then ``fit``s it, for tests that just need a committed,
    versioned structural change.

    Since issue #81 an edit is fit-free (it snapshots no version); ``fit`` is what commits the
    version. This helper does both so a caller gets a committed version in one call. Engine-free
    (the plain ``session`` fixture wires no engine), ``fit`` still snapshots a ``kind="fit"``
    version recording the edited model — the fit itself is skipped. Returns the ``fit`` result."""
    from petab_mcp import operations as O

    def _reauthor(session, extra_reactions=(), *, justification="test", **kwargs):
        body = "".join(f"  {line}\n" for line in extra_reactions)
        antimony = _TOY_BASE_MODEL.format(extra=body)
        O.set_model(session, antimony, justification=justification, **kwargs)
        return session.fit()

    return _reauthor


@pytest.fixture
def broken_model():
    """An ``SbmlModel`` missing entities the fixed observable/condition tables need, for tests
    that assert validation rejects it. Built here rather than in the server package: the
    production build path is ``operations.set_model`` -> ``SbmlModel.from_antimony``, so a
    text->model helper is a test fixture, not shipped API."""
    from petab.v2.models.sbml_model import SbmlModel

    return SbmlModel.from_antimony(
        "model conversion_reaction\n species A = 1;\n k1 = 0.5;\n r1: A => ; k1 * A;\nend",
        model_id="conversion_reaction",
    )


def scale_offset_problem(session, formula="observableScale_obs_B * B + observableOffset_obs_B"):
    """The toy with fontaine_sag's observation model: ``obs_B`` reads ``formula`` over two
    placeholders, which each measurement fills with the estimated ``scale_B`` and ``offset_B``."""
    p = session.problem
    p = session.problem = p.replace(
        observable_df=p.observable_df.assign(
            observableFormula=formula,
            observablePlaceholders="observableScale_obs_B;observableOffset_obs_B",
        ),
        measurement_df=p.measurement_df.assign(observableParameters="scale_B;offset_B"),
    )
    for pid, value in (("scale_B", 1.0), ("offset_B", 0.0)):
        p.parameter_df.loc[pid] = p.parameter_df.loc["k1"]
        p.parameter_df.loc[pid, ["parameterScale", "lowerBound", "upperBound"]] = ["lin", -10, 10]
        p.parameter_df.loc[pid, ["nominalValue", "estimate"]] = [value, True]
    return p


@pytest.fixture
def session(yaml_path, tmp_path):
    from petab_mcp.references import StubReferenceResolver
    from petab_mcp.session import PetabSession

    return PetabSession(
        yaml_path,
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
    )


def solve_sigma(session):
    """Estimate the toy's ``sigma_B`` and hand it to each measurement as a noise override, the one
    way the fit solves it analytically: ``toy_v2`` names it in the noise formula. The problem."""
    p, name = session.problem, "noiseParameter1_obs_B"
    p = session.problem = p.replace(
        observable_df=p.observable_df.assign(noiseFormula=name, noisePlaceholders=name),
        measurement_df=p.measurement_df.assign(noiseParameters="sigma_B"),
    )
    p.parameter_df.loc["sigma_B", "estimate"] = True
    return p


@pytest.fixture(scope="session", autouse=True)
def _private_tempdir_per_worker(tmp_path_factory):
    """Give each xdist worker its own ``tempfile.gettempdir()``.

    `amici_build_root` below is already worker-private, but only tests that ASK for it get that
    isolation. Anything constructing a server without an explicit `build_root` --
    `create_server(...)` in test_make_changes/test_server, the commonest shape -- falls back to
    `AmiciEngine`'s default, `tempfile.gettempdir()/petab_mcp_amici`. That is ONE directory shared
    by every worker AND by every concurrent test session on the machine, keyed by the hash of the
    same toy model nearly all of them use. Workers then compile into and clear the same
    `pypesto_<hash>` path, and one of them loses:

        fit rejected: [Errno 2] No such file or directory:
        '/tmp/.../petab_mcp_amici/pypesto_10ba47402a196890'

    reported as an ill-posed model, which is a wrong and expensive diagnosis. Raising `-n` from 4
    to 8 made it show up; it was always a race, just a narrower one. `tempfile.gettempdir()`
    returns `tempfile.tempdir` when set, so pointing that at the worker's own tree fixes every
    caller of the default at once rather than one test helper at a time.
    """
    import tempfile

    previous = tempfile.tempdir
    tempfile.tempdir = str(tmp_path_factory.mktemp("tmpdir"))
    try:
        yield
    finally:
        tempfile.tempdir = previous


@pytest.fixture(scope="session")
def amici_build_root(tmp_path_factory):
    """One AMICI build root shared by the whole test session.

    The engine caches compiled models by SBML hash, and nearly every test here uses the same
    toy model — but a function-scoped ``tmp_path`` gave each test a private build root, so the
    cache could never hit and every test paid a fresh ~60-90s C++ compile (fit tests twice
    over, since pyPESTO builds its own module). Sharing the root lets a structure compile once
    per session. Nothing leaks between tests: the root holds only compiled artifacts, keyed by
    the hash of the model that produced them, and a genuinely different model still gets its
    own build directory.
    """
    return tmp_path_factory.mktemp("amici_build_root")


@pytest.fixture
def engine(session, amici_build_root):
    from petab_mcp.engine import AmiciEngine

    return AmiciEngine(session, build_root=str(amici_build_root))


@pytest.fixture
def fit_session(session, amici_build_root):
    """A session with the AMICI engine wired and auto-fit on (small n_starts).

    Use for tests that exercise the ``fit`` path; the engine is reachable as
    ``fit_session.engine``.
    """
    from petab_mcp.engine import AmiciEngine

    session.engine = AmiciEngine(session, build_root=str(amici_build_root))
    session.auto_fit = True
    session.auto_fit_starts = 2
    return session


def _write_empty_sbml(path: Path, model_id: str = "conversion_reaction") -> None:
    import libsbml

    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    model.setId(model_id)
    model.setMetaId(model_id)
    libsbml.writeSBMLToFile(doc, str(path))


def with_empty_sbml(yaml_path) -> None:
    """Point a copy of the toy's YAML at an EMPTY SBML model, the shape a model-less problem ships
    in (the toy itself ships Antimony)."""
    yaml_path = Path(yaml_path)
    _write_empty_sbml(yaml_path.parent / "conversion_reaction.xml")
    yaml_path.write_text(
        yaml_path.read_text().replace(
            "location: model.ant\n    language: antimony",
            "location: conversion_reaction.xml\n    language: sbml",
        )
    )


@pytest.fixture
def empty_yaml(tmp_path) -> str:
    """A PEtab problem that ships WITHOUT a model (empty SBML, no model.ant)."""
    work = tmp_path / "empty"
    work.mkdir()
    for name in ("problem.yaml", "measurements.tsv", "observables.tsv", "parameters.tsv"):
        shutil.copy(DATA_DIR / name, work / name)
    with_empty_sbml(work / "problem.yaml")
    return str(work / "problem.yaml")


@pytest.fixture
def add_condition():
    """Return a helper giving a copied toy problem one condition that sets ``target`` to
    ``value``, applied by an experiment every measurement is taken in — the v2 shape of a
    one-column v1 condition table."""

    def _add(yaml_path, target: str, value: float) -> None:
        work = Path(yaml_path).parent
        (work / "conditions.tsv").write_text(
            f"conditionId\ttargetId\ttargetValue\nc0\t{target}\t{value}\n", encoding="utf-8"
        )
        (work / "experiments.tsv").write_text(
            "experimentId\ttime\tconditionId\ne0\t0\tc0\n", encoding="utf-8"
        )
        meas = work / "measurements.tsv"
        meas.write_text(meas.read_text().replace("obs_B\t\t", "obs_B\te0\t"), encoding="utf-8")
        yaml = Path(yaml_path)
        yaml.write_text(
            yaml.read_text()
            + "condition_files:\n- conditions.tsv\nexperiment_files:\n- experiments.tsv\n",
            encoding="utf-8",
        )

    return _add


@pytest.fixture
def empty_session(empty_yaml, tmp_path):
    """A session whose problem ships model-less — ``has_model()`` is False until ``set_model``."""
    from petab_mcp.references import StubReferenceResolver
    from petab_mcp.session import PetabSession

    return PetabSession(
        empty_yaml,
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
    )


@pytest.fixture
def dosed_session(empty_yaml, tmp_path):
    """A model-less session whose one experiment pre-equilibrates with the condition target
    ``dose`` at 0 and sets it to 1 at t = 0, ``obs_B`` (``B``) measured after."""
    from petab_mcp.references import StubReferenceResolver
    from petab_mcp.session import PetabSession

    work = Path(empty_yaml).parent
    (work / "conditions.tsv").write_text(
        "conditionId\ttargetId\ttargetValue\npre\tdose\t0\ntreat\tdose\t1\n", encoding="utf-8"
    )
    (work / "experiments.tsv").write_text(
        "experimentId\ttime\tconditionId\ne0\t-inf\tpre\ne0\t0\ttreat\n", encoding="utf-8"
    )
    meas = work / "measurements.tsv"
    meas.write_text(meas.read_text().replace("obs_B\t\t", "obs_B\te0\t"), encoding="utf-8")
    yaml = Path(empty_yaml)
    yaml.write_text(
        yaml.read_text()
        + "condition_files:\n- conditions.tsv\nexperiment_files:\n- experiments.tsv\n",
        encoding="utf-8",
    )
    return PetabSession(
        empty_yaml, provenance_dir=str(tmp_path / "prov"), resolver=StubReferenceResolver()
    )
