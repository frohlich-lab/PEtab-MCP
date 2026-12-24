"""The schemes the chain tests join their rows under, and what a built chain says of its reaction."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path

import petab_mcp.mechanisms as M
from petab_mcp.notation import statement_text
from petab_mcp.statements import Composed, roles

#: The reactions written for each chain, by its rows: the first, unless a test asks for another.
SCHEMES = json.loads((Path(__file__).parent / "data" / "schemes.json").read_text())


def scheme_for(stmts, law: str, which: int = 0) -> str:
    """The scheme of the rows ``stmts``, joined: the ``which``-th reaction :data:`SCHEMES` has for
    them at ``law``, which reads each amount by its role alone (``k*enz_0``). A degradation lets go
    what it does not name."""
    rows = " | ".join(statement_text(s.to_json()) for s in stmts)
    if rows not in SCHEMES:
        raise LookupError(f"tests/data/schemes.json has no scheme for `{rows}`: write one")
    types = [type(s).__name__ for s in stmts]
    names = "|".join({r for t in types for r in roles(t)})
    rate = re.sub(rf"\b(?:{names})(?:_\d+)*\b", r"amount(\g<0>)", law)
    ends = " delete_molecules" if types[-1] == "DecreaseAmount" else ""
    return f"{SCHEMES[rows][which]} @ {rate}{ends}"


def with_scheme(definition: dict, stmts) -> dict:
    """``definition``, its ``rate`` (and ``reaction``, :func:`scheme_for`'s ``which``) written as a
    scheme for ``stmts``."""
    out = {k: v for k, v in definition.items() if k not in ("rate", "reaction")}
    return out | {"scheme": scheme_for(stmts, definition["rate"], definition.get("reaction", 0))}


def said(reaction: dict) -> str | None:
    """A built chain's composed ``reaction`` (:attr:`mechanisms.Emission.reaction`) as rows write
    one, each molecule in the states it is in but its start; ``None`` where none is composed."""
    if not reaction:
        return None

    def plainly(agent):
        a = deepcopy(agent)
        a.mods = [m for m in a.mods if m.is_modified]
        a.activity = a.activity if a.activity is not None and a.activity.is_active else None
        a.bound_conditions = [b for b in a.bound_conditions if b.is_bound]
        return M._agent_said(a)

    composed = Composed.from_json(reaction)
    return " -> ".join(" + ".join(map(plainly, side)) or "nothing" for side in (
        composed.takes, [x for x, e in composed.makes if e > 0]))
