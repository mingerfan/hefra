"""Command line: list the tools, call one, or serve them over MCP stdio."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

from .mcp import protected_stdout, serve
from .tools import PlanServer


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m arthas.plan_server", description=__doc__)
    parser.add_argument("--workspace", type=Path, help="scratch, derived targets and bundles "
                        "(default: $ARTHAS_PLAN_WORKSPACE or ~/.cache/hefra-arthas-plan)")
    parser.add_argument("--b3", action="store_true", help="enable the three staged ResNet-20 tools")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="print the tool catalogue (MCP tool descriptions)")
    call = sub.add_parser("call", help="call one tool and print its result envelope")
    call.add_argument("tool")
    group = call.add_mutually_exclusive_group()
    group.add_argument("--args", default="{}", help="arguments as a JSON object")
    group.add_argument("--args-file", type=Path, help="arguments from a JSON file")
    sub.add_parser("serve", help="serve the tools as an MCP server over stdio")
    args = parser.parse_args(argv)

    server = PlanServer(args.workspace)
    with ExitStack() as resources:
        if args.b3:
            from .b3 import register
            resources.enter_context(register(server))
        return dispatch(server, args)


def dispatch(server, args):
    if args.command == "serve":
        serve(server)
        return 0
    with protected_stdout() as out:
        if args.command == "list":
            out.write(json.dumps(server.list_tools(), indent=2, ensure_ascii=False) + "\n")
            return 0
        try:
            arguments = json.loads(args.args_file.read_text(encoding="utf-8") if args.args_file else args.args)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"cannot read arguments: {exc}", file=sys.stderr)
            return 2
        envelope = server.call(args.tool, arguments)
        out.write(json.dumps(envelope, indent=2, ensure_ascii=False) + "\n")
        return 0 if envelope["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
