"""Search and revalidate HEFRA Stage 2 plans from a source checkout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import api
from .backend import Connection, connect
from .native_policy import MACHINE
from .native_search import Refusal, save


def parser():
    p = argparse.ArgumentParser(prog="hefra arthas", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", required=True, type=Path, help="new or empty experiment directory")
    common.add_argument("--remote", choices=("local", "mcp", "scnet-gpu9"), default="local",
                        help="direct local calls (default), isolated MCP process, or SSH and Slurm")
    common.add_argument("--server-script", help="custom MCP launcher, required on SCNet")
    common.add_argument("--ssh-config", type=Path)
    common.add_argument("--gpu-count", type=int, choices=range(1, 9), help="expected allocation / Slurm request")
    common.add_argument("--time-limit", default="04:00:00", help="Slurm time limit HH:MM:SS")

    s = sub.add_parser("search", parents=[common], help="run a baseline, search or 1 vs 2 A800 comparison")
    s.add_argument("--benchmark", choices=api.BENCHMARKS, default=api.NATIVE)
    s.add_argument("--variant", type=json.loads, default={}, help='JSON object, e.g. {"degree": 7}')
    s.add_argument("--phase", choices=api.PHASES, default="p1",
                   help="native baseline, configuration, schedule, all three, or fixed one vs two GPU P2P")
    s.add_argument("--policy", choices=("rule", "external", "llm"), default="rule")
    s.add_argument("--machine")
    s.add_argument("--provider", default="openai")
    s.add_argument("--model", default="")
    s.add_argument("--max-trials", type=int, default=16)
    s.add_argument("--confirm-rounds", type=int, default=3)
    s.add_argument("--min-gain", type=float, default=.03)
    s.add_argument("--repeats", type=int)
    s.add_argument("--warmup", type=int, default=1)
    s.add_argument("--primary-only", action="store_true", help="P1 diagnostic using seed 17 image 0 only")
    s.add_argument("--trace", action="store_true", help="separate P3 diagnostic runs")
    s.add_argument("--base-config", type=Path, help="P3 input from P2 recommendation.json")
    s.add_argument("--replay", type=Path, help="external JSONL, recorded replies directory, or full run directory")
    a = sub.add_parser("apply", parents=[common], help="verify a native selection on fresh inputs")
    a.add_argument("--selection", type=Path, required=True)
    b = sub.add_parser("b3", parents=[common], help="staged ResNet-20 on one and two GPUs with host refreshes")
    source = b.add_mutually_exclusive_group()
    source.add_argument("--plan", type=Path, help="use saved JSON instead of making a model call")
    source.add_argument("--key-file", type=Path, help="use the specified OpenAI key file")
    b.add_argument("--model", default="")
    slots = sub.add_parser("slots", parents=[common], help="verify slot code and prepare proposals")
    slots.add_argument("--scenarios", default="external,override,pass,batch")
    slots.add_argument("--gpus", help="comma-separated subset of allocated physical IDs")
    slots.add_argument("--sources", action="append", default=[], metavar="SCENARIO=DIR")
    slots.add_argument("--repeats", type=int, default=3)
    return p


def _slots(args, conn, out):
    from . import slotflow
    scenarios = args.scenarios.split(",")
    if set(scenarios) - set(slotflow.SCENARIOS) or len(set(scenarios)) != len(scenarios) or args.repeats < 1:
        raise ValueError("expected distinct scenarios from external,override,pass,batch and positive repeats")
    sources = {}
    for value in args.sources:
        name, _, path = value.partition("=")
        if name not in scenarios or name == "batch" or name in sources or not path or not Path(path).is_dir():
            raise ValueError(f"invalid --sources {value}")
        sources[name] = Path(path)
    with connect(conn, out, "slots") as server:
        available = api.allocation(server, conn.count("slots"))
        gpus = args.gpus.split(",") if args.gpus else available
        if len(gpus) != len(set(gpus)) or not set(gpus) <= set(available):
            raise ValueError("select distinct allocated GPUs")
        result = slotflow.run(server, scenarios, machine=MACHINE, gpus=gpus, out=out,
                              sources=sources, repeats=args.repeats)
    return int(any(row["status"] != "passed" for row in result["scenarios"].values()))


def _b3(args, conn, out):
    from . import b3
    conn.validate("b3")
    plan = api.read(args.plan) if args.plan else b3.plan_from_openai(args.key_file, args.model)
    b3.candidates(plan, ["gpu0", "gpu1"])
    save(out / "plan.json", plan)
    with connect(conn, out, "b3") as server:
        if not {"b3_info", "b3_prepare", "b3_invoke"} <= {tool["name"] for tool in server.list_tools()}:
            raise ValueError("the server launcher must enable --b3")
        result = b3.run_pair(server, plan, out)
    print(f"staged 1 GPU / 2 GPU wall time ratio {result['speedup']:.4f}x")
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    fields = vars(args)
    conn = Connection(**{k: fields.pop(k) for k in ("remote", "gpu_count", "time_limit", "server_script", "ssh_config")})
    command = fields.pop("command")
    try:
        if command == "b3":
            return _b3(args, conn, api.fresh(args.out))
        if command == "slots":
            return _slots(args, conn, api.fresh(args.out))

        def progress(line):
            print(line, flush=True)

        if command == "search":
            result = api.plan(api.PlanRequest(**fields, connection=conn), progress=progress)
        else:
            result = api.apply(**fields, connection=conn, progress=progress)
        print(f"{result.status} ({result.stop_reason})  {result.report}")
        if result.selection:
            print(result.selection)
        return int(not result.ok)
    except (ValueError, KeyError, OSError, RuntimeError, Refusal) as exc:
        print(f"[hefra arthas] {exc}", file=sys.stderr)
        return 2
