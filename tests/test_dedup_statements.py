"""The de-dup on the ``statements`` route, where every rate is an assignment rule.

A model built from statements multiplies each rate law by a rule-defined rate, so changing a rate
leaves every reaction as it was. These drive the in-process MCP server with real fits, as
``test_make_changes.py`` does: the de-dup only skips against a HEAD that was fitted.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from conftest import confirmed

from petab_mcp.references import StubReferenceResolver
from petab_mcp.server import create_server

YAML_PATH = Path(__file__).parent / "data" / "toy_v2" / "problem.yaml"

_ROW = {
    "statement": {"type": "PopulationTransition", "source": {"name": "A"}, "target": {"name": "B"}},
    "prefix": "conv",
}


def _mechanism(policy: str, rate: str) -> dict:
    return {
        "statement_type": "PopulationTransition",
        "policy": policy,
        "scheme": f"source() >> target() @ {rate}",
        "parameters": ["vmax", "K"],
    }


# Both build the reaction `conv_rate0_0 * A`; only the rule for `conv_rate0_0` differs.
_SATURATING = _mechanism("saturating", "vmax / (K + amount(source))")
_STEEPER = _mechanism("steeper", "vmax / (K + amount(source)^2)")


def _server(tmp_path):
    entity_map = tmp_path / "entities.json"
    entity_map.write_text('{"A": {"name": "A"}, "B": {"name": "B"}}')
    return create_server(
        str(YAML_PATH),
        provenance_dir=str(tmp_path / "prov"),
        resolver=StubReferenceResolver(),
        auto_fit=True,
        entity_map=str(entity_map),
    )


def _call(mcp, name, args):
    return asyncio.run(mcp.call_tool(name, args)).structured_content


def _change(mcp, policy, mechanisms=()):
    args = {"justification": policy, "statements": [_ROW], "bindings": {"conv": policy},
            "n_starts": 2}
    return _call(mcp, "make_changes", {**args, "mechanisms": list(mechanisms)})


def _rows(mcp):
    return _call(mcp, "get_model", {"format": "statements"})["result"]


def test_a_rate_only_change_is_fitted_not_deduplicated(tmp_path):
    """REGRESSION: a change to a rate alone came back as a duplicate of HEAD and was never
    fitted."""
    mcp = _server(tmp_path)
    assert _change(mcp, "saturating", [_SATURATING])["committed"] is True
    res = _change(mcp, "steeper", [_STEEPER])
    assert res["committed"] is True and res["version"] == 1, res["message"]


def test_a_duplicate_leaves_no_rows_behind(tmp_path):
    """REGRESSION: a refused duplicate's rows became the model's rows, so the next edit built on
    rows nothing had accepted. The same mechanism under another name builds version 0's model
    exactly: it is refused, and the rows and the run's library stay as they were."""
    mcp = _server(tmp_path)
    _change(mcp, "saturating", [_SATURATING])
    rows = _rows(mcp)

    res = _change(mcp, "renamed", [{**_SATURATING, "policy": "renamed"}])
    assert res["no_change"] is True and res["duplicate_of_version"] == 0

    assert _rows(mcp) == rows
    unknown = _change(mcp, "renamed")
    assert unknown["applied"] is False and "no policy is named 'renamed'" in unknown["error"]


def test_a_revert_to_an_earlier_rate_is_refused_as_that_version(tmp_path):
    """REGRESSION: going back to version 0's rate was refused as a duplicate of HEAD, which holds
    a different one. Version 0 stands for it: refused, naming version 0, and the rows stay HEAD's."""
    mcp = _server(tmp_path)
    _change(mcp, "saturating", [_SATURATING])
    _change(mcp, "steeper", [_STEEPER])
    rows = _rows(mcp)

    back = confirmed(lambda: _change(mcp, "saturating"))
    assert back["applied"] is False and "identical to v0" in back["error"], back["error"]
    assert back["version"] == 1 and _rows(mcp) == rows
