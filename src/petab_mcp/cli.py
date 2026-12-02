"""Command-line entry point: ``petab-mcp --petab-yaml PATH``.

Starts the local MCP server (stdio transport) for the given PEtab problem (v2; a v1 problem
is upgraded on load). The process's stderr goes to ``<store>/stderr.log``. With
``--fit-pool ADDRESS`` the fits run on the pool ``petab-mcp-pool`` runs there (README, "Fitting on
SLURM").
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, BinaryIO

from . import criteria
from .server import create_server, statements_extra_missing
from .session import store_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="petab-mcp",
        description="Local MCP server for interacting with a PEtab v2 problem.",
    )
    parser.add_argument(
        "--petab-yaml",
        default=os.environ.get("PETAB_MCP_YAML"),
        help="Path to the PEtab problem YAML, v2 or v1 (or set PETAB_MCP_YAML).",
    )
    parser.add_argument(
        "--build-root",
        default=os.environ.get("PETAB_MCP_BUILD_ROOT"),
        help="Directory for AMICI-compiled models (defaults to a temp dir).",
    )
    parser.add_argument(
        "--provenance-dir",
        default=os.environ.get("PETAB_MCP_PROVENANCE_DIR"),
        help="Directory for provenance + version snapshots (default: <problem>/.petab_mcp).",
    )
    parser.add_argument(
        "--reference-validation",
        default=os.environ.get("PETAB_MCP_REFERENCE_VALIDATION", "best_effort"),
        choices=["required", "best_effort", "off"],
        help="How strictly to validate operation references against PubMed.",
    )
    parser.add_argument(
        "--skills-dir",
        default=None,
        help="Directory of tool-usage skills to expose "
        "(default: PETAB_MCP_SKILLS_DIR, else the bundled _skills).",
    )
    parser.add_argument(
        "--criterion",
        # `None`, NOT the environment's value: the session resolves an omitted criterion
        # (argument, else environment, else bic — `criteria.resolve`) in the one place that holds
        # it, so there is a single read of the variable rather than several that could disagree.
        default=None,
        choices=sorted(criteria.PENALTIES),
        help="Complexity penalty to rank models by. bic = k*ln(n) (the default); "
        "caic = k*(ln(n)+1), stricter still; aic = 2k; aicc = AIC with the small-sample "
        "correction; hqc = Hannan-Quinn, 2k*ln(ln(n)); tic = Takeuchi, 2*k_eff, charging the "
        "effective parameter count the fit reports. Defaults to PETAB_MCP_CRITERION, else bic.",
    )
    parser.add_argument(
        "--entity-map",
        default=None,
        help="JSON binding the problem's species to INDRA agents; offers make_changes the "
        "`statements` route in place of `antimony` and `model_edits` (see petab_mcp.seeding).",
    )
    parser.add_argument(
        "--constraints",
        default=None,
        metavar="PATH",
        help="With --entity-map: causal claims every model must make (petab_mcp.constraints), "
        "one per line, each ending `, directly` or `, indirectly`; make_changes refuses a model "
        "that breaks one.",
    )
    parser.add_argument(
        "--constraint-updates",
        default="off",
        choices=["off", "any"],
        help="With --constraints: 'any' offers set_constraints, which replaces them during the "
        "session (default off: the tool does not exist).",
    )
    parser.add_argument(
        "--no-merge-hints",
        dest="merge_hints",
        action="store_false",
        default=os.environ.get("PETAB_MCP_MERGE_HINTS", "1") != "0",
        help="Withhold the merge hints every fit result carries, and the tool-description and "
        "skill prose that names them (or set PETAB_MCP_MERGE_HINTS=0). get_fit_diagnosis still "
        "prices ties.",
    )
    parser.add_argument(
        "--transport",
        default="stdio",
        choices=["stdio", "sse", "streamable-http"],
        help="MCP transport (default: stdio).",
    )
    parser.add_argument(
        "--fit-pool",
        default=os.environ.get("PETAB_MCP_FIT_POOL"),
        metavar="ADDRESS",
        help="Run fits on the petab-mcp-pool whose scheduler is at ADDRESS (tcp://host:port, or "
        "set PETAB_MCP_FIT_POOL); needs the dask extra and a --build-root its workers share.",
    )
    return parser


def _send_stderr_to(path: Path) -> None:
    """Point fd 2 at ``path``, because nobody reads a server's stderr. This catches Python, every
    logging stream handler (AMICI's rate-limited one, fides'), native code, compilers and the
    pyPESTO workers, which inherit fd 2. One line on the real stderr says where it all went."""
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"petab-mcp: stderr goes to {path}", file=sys.stderr, flush=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(fd, 2)
    os.close(fd)


class _ProtocolStdout:
    """``sys.stdout`` under the stdio transport: ``buffer`` is the JSON-RPC channel, and any text
    written goes to stderr."""

    def __init__(self, channel: BinaryIO) -> None:
        self.buffer = channel

    def __getattr__(self, name: str) -> Any:
        return getattr(sys.stderr, name)


def _reserve_stdout_for_the_protocol() -> None:
    """Under the stdio transport fd 1 IS the JSON-RPC channel, and neither mcp nor FastMCP guards it:
    AMICI ``print()``s a failed build's whole compiler log to stdout, and native code, compiler
    subprocesses and pyPESTO workers inherit fd 1. In the channel, any of it is a line the client
    cannot parse, or a partial line that swallows the reply written after it. So the protocol gets
    a private duplicate of the channel and fd 1 becomes stderr for everything else. The MCP SDK
    wraps ``sys.stdout.buffer`` once, when the transport starts, so that is the one attribute that
    has to lead to the channel."""
    channel = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = _ProtocolStdout(channel)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.petab_yaml:
        print(
            "error: no PEtab YAML given. Pass --petab-yaml PATH or set PETAB_MCP_YAML.",
            file=sys.stderr,
        )
        return 2
    if args.constraint_updates == "any" and not args.constraints:
        print(
            "error: --constraint-updates any needs --constraints (a file holding none starts with "
            "none).",
            file=sys.stderr,
        )
        return 2
    if args.constraints and not args.entity_map:
        print(
            "error: --constraints needs --entity-map: a constraint is a claim the statements route's "
            "rows make, and only that route builds from statements.",
            file=sys.stderr,
        )
        return 2
    if args.entity_map and (missing := statements_extra_missing()):
        print(f"error: --entity-map: {missing}", file=sys.stderr)
        return 2
    if args.fit_pool and not args.build_root:
        print(
            "error: --fit-pool needs --build-root (or PETAB_MCP_BUILD_ROOT) on storage the pool's "
            "workers share: they import the compiled models by the same path, and the default "
            "temp dir is local to this node.",
            file=sys.stderr,
        )
        return 2
    # stderr first: the stdout guard points fd 1 at whatever fd 2 is by then.
    _send_stderr_to(store_root(args.petab_yaml, args.provenance_dir) / "stderr.log")
    if args.transport == "stdio":
        _reserve_stdout_for_the_protocol()
    server = create_server(
        args.petab_yaml,
        build_root=args.build_root,
        provenance_dir=args.provenance_dir,
        reference_mode=args.reference_validation,
        skills_dir=args.skills_dir,
        criterion=args.criterion,
        entity_map=args.entity_map,
        constraints=args.constraints,
        constraint_updates=args.constraint_updates,
        cluster=args.fit_pool,
        merge_hints=args.merge_hints,
    )
    server.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
