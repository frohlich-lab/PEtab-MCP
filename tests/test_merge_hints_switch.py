"""``create_server(merge_hints=False)`` withholds the merge hints alone, with the prose that names
them, and sends everything else as before (the merge-hints ablation arm)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from petab_mcp import withheld
from petab_mcp.identifiability import UNHINTED_TIE
from petab_mcp.references import StubReferenceResolver
from petab_mcp.server import create_server

YAML_PATH = Path(__file__).parent / "data" / "toy_v2" / "problem.yaml"

_BRACKETS = "⟦⟧⟪⟫"


def _server(tmp_path, **switches):
    name = "_".join(f"{k}{int(v)}" for k, v in switches.items()) or "default"
    return create_server(
        str(YAML_PATH),
        provenance_dir=str(tmp_path / name),
        resolver=StubReferenceResolver(),
        auto_fit=False,
        **switches,
    )


def test_off_cuts_the_hints_and_their_warning_and_keeps_the_priced_ties():
    """Only what arrives unasked with a fit goes: the diagnosis' `merge_candidates`, `dscore`
    included, is what an agent asks for, so it stays."""
    tie = {"parameters": ["k1", "k2"], "dnll": 0.01, "dscore": -4.6, "merge_improves_score": True}
    other = {"level": "warning", "source": "edit", "message": "rename merged `k3` into `k1`"}
    result = {
        "bic": 12.5,
        "merge_hints": [{"parameters": ["k1", "k2"], "take": {"op": "rename"}}],
        "n_merge_hints": 3,
        "messages": [{**other, "message": f"{UNHINTED_TIE}v2, ..."}, other],
        "diagnosis": {"merge_candidates": {"ties": [tie], "n_merges_improving_score": 1}},
    }
    sent = withheld.withhold(result, fix_pointers=True, merge_hints=False)
    assert sent == {
        "bic": 12.5,
        "messages": [other],
        "diagnosis": result["diagnosis"],
    }
    assert withheld.withhold(result, fix_pointers=True, merge_hints=True) == result


def test_the_prose_keeps_one_side_and_no_brackets():
    text = "a⟦, b⟧⟪ and c⟫ d⟦ e⟧."
    assert withheld.render(text, True) == "a, b d e."
    assert withheld.render(text, False) == "a and c d."


def test_every_result_and_its_json_text_leave_without_them(tmp_path):
    payload = {"bic": 1.0, "merge_hints": [{"parameters": ["k1", "k2"]}], "n_merge_hints": 1}
    for hints in (True, False):
        mcp = _server(tmp_path, merge_hints=hints)

        @mcp.tool
        def scored() -> dict:
            return payload

        result = asyncio.run(mcp.call_tool("scored", {}))
        sent = (result.structured_content, json.loads(result.content[0].text))
        assert all(s == (payload if hints else {"bic": 1.0}) for s in sent)


def _agent_text(mcp) -> str:
    """Every tool description and the reading-fits skill, as the agent reads them."""

    async def go():
        tools = await mcp.list_tools()
        skill = await mcp.call_tool("get_skill", {"name": "reading-fits"})
        return [t.description or "" for t in tools] + [b.text for b in skill.content]

    return "\n".join(asyncio.run(go()))


def test_off_no_description_or_skill_names_them_and_on_they_read_as_before(tmp_path):
    """The bracketed prose renders away either way; withheld, nothing tells the agent to look for
    a field it will never get."""
    on = _agent_text(_server(tmp_path, merge_hints=True))
    off = _agent_text(_server(tmp_path, merge_hints=False))
    assert not any(b in on + off for b in _BRACKETS)
    assert "merge_hints" in on and "n_merge_hints" in on
    assert "merge_hints" not in off
    assert "the `residual_structure` verdict, and `merge_hints`" in on
    assert "noise), and the `residual_structure` verdict." in off


def test_fix_pointers_off_still_cuts_the_hints_and_keeps_the_prose(tmp_path):
    """The two switches are independent: the older arm's descriptions are unchanged."""
    mcp = _server(tmp_path, fix_pointers=False)
    assert "merge_hints" in _agent_text(mcp)
    sent = withheld.withhold({"merge_hints": [{}], "bic": 1}, fix_pointers=False, merge_hints=True)
    assert sent == {"bic": 1}
