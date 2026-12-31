"""The regulator corpus (``tests/data/regulator_corpus``): the repros from the reviews of
PEtab-MCP#127 and #128 and the mechanisms agents wrote in a sweep that, between them, reach every
line and branch of the package the whole set reached, and every kind of verdict, through the check
of the regulators a chain implies (:mod:`petab_mcp.regulation`).

- ``rows.json``: rows as a model states them, with their bindings and the mechanisms they use,
  each regulator a control row (``x0: D inhibits A``) joined to the row it drives by one binding
  (``x0+conv``), built as `make_changes` builds them (:func:`problem_sbml.to_antimony`), ``time``
  over an entry's ``times`` where it gives them, and signed again on its ``problem`` where it gives
  one (a parameter table, conditions, measurement times and the model's values:
  :func:`regulation.resign` as a commit does).
- ``mechanisms.json``: mechanisms alone (sweep_indra_55max's), each a reader of amounts other
  than its roles re-expressed as the subjects of control rows joined to it (``inputs``, rows on
  agents named by role), built on a statement of agents named by role with every complex its
  rules start from present, as other rows would make them. An entry's ``companions`` (rows and
  their bindings, as ``rows.json`` gives them) are built with it: rows giving the sites its rules
  name that the original model's other rows gave.

For each entry: no crash, done within :data:`BOUND` seconds, a refusal only of a kind
:data:`PROVEN` lists, and each direction a built row records borne out by J at points of its own,
apart from the check's; a row with no J records none. ``verdicts.json`` holds each entry's verdict and the kinds its rows record,
so a change to any shows in review: ``python tests/test_regulator_corpus.py`` writes it again.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pysb
import pytest
import sympy
from indra.statements import Agent, stmts_from_json

from petab_mcp import mechanisms as M
from petab_mcp import notation, problem_sbml, regulation
from petab_mcp import operations as O
from petab_mcp.errors import PetabMcpError
from petab_mcp.schemes import placeholder
from petab_mcp.statements import JOIN, Composed, with_defaults

CORPUS = Path(__file__).parent / "data" / "regulator_corpus"
#: Seconds one entry may take.
BOUND = 60.0
#: What a refusal may be, each by what its message says: an input a joint scheme reads nowhere, an
#: agent no joined statement names, and an input no rate the row has can change with (one that
#: needs the product present apart). Any other claim is recorded, never refused.
KINDS = {
    "unread": r"the scheme reads \S+ nowhere",
    "unnamed": r"which its statement does not name",
    "unformed": r"nothing in the model forms",
    "unseen": r"its products absent, does not change with it",
    "needs_product": r"needs the product present, and the net rate of its reaction holds",
}
PROVEN = set(KINDS)


def _entries() -> list[dict]:
    rows = json.loads((CORPUS / "rows.json").read_text())
    alone = json.loads((CORPUS / "mechanisms.json").read_text())
    return [{**e, "form": "rows"} for e in rows] + [{**e, "form": "alone"} for e in alone]


def _library(definitions) -> dict:
    library = dict(M.REGISTRY)
    for definition in definitions:
        library[(definition["statement_type"], definition["policy"])] = M.written(definition)
    return library


def _rows(entry) -> tuple[pysb.Model, list]:
    """``entry``'s rows built as `make_changes` builds them, and the model they built."""
    library = _library(entry.get("mechanisms", []))
    built = M.bindings(*O.bound_rows(entry["rows"], entry["bindings"], library))
    seen = {}
    record = regulation.record

    def kept(model, built, emissions, times=None):
        seen.update(model=model, emissions=record(model, built, emissions, times))
        return seen["emissions"]

    regulation.record = kept
    try:
        times = entry.get("times") and tuple(entry["times"])
        problem_sbml.to_antimony(built, {}, library, times=times)
    finally:
        regulation.record = record
    return seen["model"], seen["emissions"]


def _alone(entry) -> tuple[pysb.Model, list]:
    """``entry``'s mechanism on a statement of agents named by role (row ``r``), joined to its
    ``inputs`` before it, built with its ``companions`` and expanded as the model is."""
    definition = entry["mechanism"]
    library = _library([definition])
    inputs = [notation.parse(row) for row in entry.get("inputs", [])]
    stmts = [*stmts_from_json([with_defaults(row["statement"]) for row in inputs]),
             placeholder(definition["statement_type"].split(JOIN)[-1])]
    built = [M.Binding(JOIN.join([*(row["prefix"] for row in inputs), "r"]), tuple(stmts),
                       definition["policy"])]
    if companions := entry.get("companions"):
        built += M.bindings(*O.bound_rows(companions["rows"], companions["bindings"], library))
    model, emissions = M.assemble(built, {}, library)
    problem_sbml._seed(model, list(model.monomers))
    problem_sbml._expand(model)
    return model, regulation.record(model, built, emissions)


class _Problem:
    """An entry's ``problem``, as :func:`regulation.bounded` reads one."""

    def __init__(self, spec: dict):
        self.parameter_df = pd.DataFrame(spec.get("parameters") or [{"parameterId": ""}])
        self.condition_df = pd.DataFrame(spec["conditions"]) if spec.get("conditions") else None
        self.measurement_df = pd.DataFrame({"time": spec.get("times", [0.0]), "experimentId": ""})
        self.experiment_df = None
        self.model = self
        self.values = spec.get("values", {})

    def get_parameter_value(self, pid: str) -> float:
        return self.values[pid]


def _resigned(entry, emissions) -> list:
    """``emissions`` with the kinds ``entry``'s ``problem`` records."""
    from dataclasses import asdict, replace

    record = {"bindings": {e.prefix: {"emission": asdict(e)} for e in emissions}}
    signed, _ = regulation.resign(record, _Problem(entry["problem"]))
    return [replace(e, derived=signed["bindings"][e.prefix]["emission"]["derived"])
            for e in emissions]


def _verdict(entry) -> tuple[dict, tuple | None]:
    """``entry``'s verdict, and what it built where it built."""
    try:
        built = (_rows if entry["form"] == "rows" else _alone)(entry)
        if entry.get("problem"):
            built = (built[0], _resigned(entry, built[1]))
    except PetabMcpError as exc:
        text = str(exc)
        kinds = [k for k, pattern in KINDS.items() if re.search(pattern, text)]
        return {"verdict": "refused", "kind": kinds[0] if kinds else "build"}, None
    derived = {e.rows[-1]: e.derived for e in built[1] if e.derived}
    return {"verdict": "accepted", **({"derived": derived} if derived else {})}, built


def _against(rate: regulation.NetRate, stated: str, claim: int) -> int:
    """How many of 2048 points of its own, apart from :class:`regulation.Sampled`'s, show J moving
    against ``claim`` as the regulator at ``stated`` rises."""
    generator = np.random.default_rng(1)
    symbols = sorted(rate.value.free_symbols, key=str)
    n = 2048
    columns = []
    for s in symbols:
        values = 10 ** generator.uniform(-4, 4, n)
        if not s.is_positive:
            values[: n // 8] = 0.0
        columns.append(values)
    f = sympy.lambdify(symbols, rate.value, "numpy")
    against = 0
    for symbol in rate.regulators.get(stated, ()):
        if symbol not in symbols:
            continue
        k = symbols.index(symbol)
        moved = list(columns)
        moved[k] = columns[k] * (1 + 1e-5) + 1e-5
        with np.errstate(all="ignore"):
            j0 = np.asarray(f(*columns), dtype=complex) * np.ones(n)
            j1 = np.asarray(f(*moved), dtype=complex) * np.ones(n)
        real = (np.isfinite(j0) & np.isfinite(j1) & (np.abs(j0.imag) < 1e-9)
                & (np.abs(j1.imag) < 1e-9) & (np.maximum(np.abs(j0), np.abs(j1)) > 1e-250))
        step = (j1 - j0).real[real] * claim
        hits = np.flatnonzero(real)[step < -1e-9 * np.abs(j0.real[real])]
        # Read again to 50 digits: a J written as a difference rounds to the wrong sign in floats.
        against += sum(
            regulation._precise_way(rate.value, symbols, columns, moved, h) == -claim
            for h in hits[:8]
        )
    return against


_ENTRIES = _entries()
_VERDICTS = json.loads((CORPUS / "verdicts.json").read_text()) if (CORPUS / "verdicts.json").is_file() else {}


@pytest.mark.parametrize("entry", _ENTRIES, ids=[e["id"] for e in _ENTRIES])
def test_the_corpus_entry_keeps_its_verdict(entry):
    start = time.monotonic()
    verdict, built = _verdict(entry)
    assert time.monotonic() - start < BOUND
    assert verdict["verdict"] == "accepted" or verdict["kind"] in PROVEN | {"build"}
    assert verdict == _VERDICTS.get(entry["id"]), "a changed verdict: rewrite verdicts.json"
    if built is None:
        return
    model, emissions = built
    for emission in emissions:
        implied = {k: [Agent._from_json(a) for a in v] for k, v in emission.implied.items()}
        recorded = {
            f"{kind}_{i}": emission.derived.get(f"{kind}_{i}", kind)
            for kind, agents in implied.items() for i in range(len(agents))
        }
        claims = {s: {"inhibited_by": -1, "activated_by": 1}[k] for s, k in recorded.items()
                  if k != "modulated_by"}
        if not claims:
            continue
        assert "none" not in emission.rate, "a row with no net rate records a sign"
        reaction = Composed.from_json(emission.reaction)
        rate = regulation.net_rate(regulation.binding_model(model, emission.rules), emission.rules,
                                   reaction)
        rates = [rate] if not entry.get("problem") else [
            r for r, *_ in regulation.bounded(rate, _Problem(entry["problem"]))]
        for s, claim in claims.items():
            assert not any(_against(r, s, claim) for r in rates), (
                f"{s}: J moves against what it records")


if __name__ == "__main__":
    verdicts = {}
    for entry in _ENTRIES:
        verdicts[entry["id"]] = _verdict(entry)[0]
        print(entry["id"], verdicts[entry["id"]], file=sys.stderr)
    (CORPUS / "verdicts.json").write_text(json.dumps(verdicts, indent=1, sort_keys=True) + "\n")
