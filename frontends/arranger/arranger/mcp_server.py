"""Standard JSON-RPC 2.0 over stdio MCP Server exposing Arranger deterministic tools.

Zero third-party MCP SDK dependencies; speaks Model Context Protocol (2024-11-05 /
2025-03-26) so external LLM clients (ChatGPT, Claude, Cursor, Antigravity, or web
orchestrators) can interactively drive the offline verification, 128-bit parameter
search, deterministic tuning, and Hefra/PT-DSL export loop safely without ever
executing untrusted LLM code or touching restricted report sets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback
from typing import Any

import numpy as np

from .crypto_params import (
    audit_crypto_profile,
    catalog_prompt_summary,
    get_crypto_profile,
)
from .dsl.errors import PTDSLError
from .dsl.parser import parse
from .dsl.typecheck import check
from .param_search import search_crypto_params


PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "arranger-fhe-dsl-mcp", "version": "0.1.0"}


def _hetero_schema():
    dimensions = ("length", "state_dim", "heads", "n_nodes", "features", "batch_graphs", "n_features",
                  "n_trees", "n_leaves", "bits", "batch_size", "num_experts", "k", "extra_depth",
                  "n_experts", "hidden_dim", "ffn_dim", "t", "d_model", "n_heads", "d_latent", "d_rope")
    return {
        "type": "object",
        "required": ["kind"],
        "additionalProperties": False,
        "properties": {
            "kind": {"type": "string", "enum": ["tree", "ssm", "kda", "gnn", "moe_router",
                                                "moe_parallel", "mla_hybrid"]},
            "split_down": {"type": "boolean"},
            "compact_rotations": {"type": "boolean"},
            "mode": {"type": "string", "enum": ["oblivious", "gbdt", "public", "private", "rank_sum",
                                                "ling_3_0_tiny", "ling_pack_c", "ling_pack_p", "ling_diag"]},
            **{key: {"type": "integer", "minimum": 1} for key in dimensions},
            "depth": {"type": "integer", "minimum": 0},
            "unique_splits": {"type": "integer", "minimum": 0},
            "missing": {"type": "boolean"},
            "fused_extract": {"type": "boolean"},
            "offsets": {"type": "array", "items": {"type": "integer"}, "maxItems": 65535, "uniqueItems": True,
                        "description": "Public graph src-dst offsets. Omit for dense support."},
            "layout": {"type": "string", "enum": ["cyclic", "panel"]},
            "gap": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 2},
            "packing": {"type": "string", "enum": ["compact", "server", "logits"]},
            "catalog": {"type": "string", "enum": ["single", "dual"]},
            "crypto_profile": {"type": "string", "description": "Pin a non-bootstrap Hefra 128-bit tier."},
        },
    }


def _tool_definitions() -> list[dict]:
    return [
        {
            "name": "arranger_crypto_catalog",
            "description": (
                "Return the 128-bit lattice-safe CKKS modulus chain and layered dnum catalog "
                "(including Poseidon Q43/P11 dnum=4 and Hefra 128-bit-ternary non-bootstrap tiers) "
                "with exact log2(PQ) security budgets."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_research": {
                        "type": "boolean",
                        "default": False,
                        "description": "Include non-compliant research profiles for reference only.",
                    },
                    "profile_name": {
                        "type": "string",
                        "description": "Optional single profile name for full layered schedule audit.",
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "arranger_plan_hetero",
            "description": (
                "Statically select a 128-bit Hefra ring and report depth, CC/CP and rotations. "
                "Tree takes n_features, depth, n_trees and GBDT unique_splits. SSM takes length and state_dim. "
                "KDA length is 1 or 32. GNN takes mode, n_nodes, features and batch_graphs. "
                "MoE routing takes num_experts, k and mode, with packing for ling_3_0_tiny. "
                "moe_parallel takes n_experts, hidden_dim, ffn_dim and split_down. "
                "mla_hybrid takes t, d_model, n_heads, d_latent, d_rope and compact_rotations. "
                "Accepts dimensions only. No files, source code, model execution or export."
            ),
            "inputSchema": _hetero_schema(),
        },
        {
            "name": "arranger_intake_model",
            "description": (
                "Inspect and calibrate an original plaintext model (local HF directory, ONNX file, "
                "or saved Arranger graph directory) and report graph ops, shapes, and calibration ranges."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "graph_dir": {
                        "type": "string",
                        "description": "Path to a saved Arranger Graph directory (containing graph.json and weights.npz).",
                    },
                    "model_path": {
                        "type": "string",
                        "description": "Optional path to local model (HF dir / ONNX) when importing fresh.",
                    },
                    "inputs_path": {
                        "type": "string",
                        "description": "Optional path to original input samples required alongside model_path.",
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "Optional directory where imported graph & calibration summary are saved.",
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "arranger_typecheck_dsl",
            "description": (
                "Parse and statically typecheck a PT-DSL program with strict 128-bit lattice security "
                "guard enforcement (rejects research_not_met or out-of-budget crypto_profile headers)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "program": {"type": "string", "description": "Complete PT-DSL source code."},
                    "weight_shapes": {
                        "type": "object",
                        "description": "Mapping of weight name -> list of positive int dimensions.",
                        "additionalProperties": {
                            "type": "array",
                            "items": {"type": "integer", "minimum": 1},
                        },
                    },
                    "weights_npz": {
                        "type": "string",
                        "description": "Optional path to weights.npz to infer weight_shapes automatically.",
                    },
                    "allow_research_crypto": {"type": "boolean", "default": False},
                },
                "required": ["program"],
                "additionalProperties": False,
            },
        },
        {
            "name": "arranger_param_search",
            "description": (
                "Run joint 128-bit CKKS modulus-chain & dnum Pareto search over a PT-DSL program, "
                "scoring latency, Boot count, effective dnum, and EVK/working VRAM across all legal tiers."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "program": {"type": "string", "description": "Complete PT-DSL source code."},
                    "weights_npz": {
                        "type": "string",
                        "description": "Path to weights.npz file.",
                    },
                    "weight_shapes": {
                        "type": "object",
                        "description": "Optional weight_shapes dict (synthesizes zero-mean arrays for cost search if weights_npz omitted).",
                    },
                    "require_128bit": {"type": "boolean", "default": True},
                    "max_vram_gib": {"type": "number", "description": "Optional GPU VRAM cap in GiB."},
                    "candidates": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional subset of crypto_profile names to evaluate.",
                    },
                },
                "required": ["program"],
                "additionalProperties": False,
            },
        },
        {
            "name": "arranger_run_tuner",
            "description": (
                "Run deterministic polynomial degree/domain tightening or isomorphic template clustering "
                "diagnostics on a PT-DSL program and saved calibration/heldout artifacts."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "program": {"type": "string", "description": "Complete PT-DSL source code."},
                    "weights_npz": {"type": "string", "description": "Path to weights.npz."},
                    "calibration_json": {"type": "string", "description": "Path to calibration.json."},
                    "crypto_profile": {"type": "string", "description": "Optional target crypto_profile."},
                },
                "required": ["program", "weights_npz"],
                "additionalProperties": False,
            },
        },
        {
            "name": "arranger_freeze_and_export",
            "description": (
                "Enforce 128-bit security TypeCheck, freeze the PT-DSL program, write crypto_audit.json, "
                "and optionally export a standalone Hefra slot-level package (model.py + *.f64 + manifest)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "program": {"type": "string", "description": "Complete PT-DSL source code."},
                    "weights_npz": {"type": "string", "description": "Path to weights.npz."},
                    "output_dir": {"type": "string", "description": "Destination directory for frozen artifacts."},
                    "name": {"type": "string", "description": "Identifier name for exported bundle."},
                    "export_hefra": {"type": "boolean", "default": True},
                    "lazy_rescale": {"type": "boolean", "default": True},
                    "allow_research_crypto": {"type": "boolean", "default": False},
                },
                "required": ["program", "weights_npz", "output_dir", "name"],
                "additionalProperties": False,
            },
        },
    ]


def _load_weights(weights_npz: str | None, weight_shapes: dict | None) -> dict[str, np.ndarray]:
    if weights_npz:
        with np.load(weights_npz, allow_pickle=False) as data:
            return {k: np.asarray(data[k], dtype=np.float64) for k in data.files}
    if weight_shapes:
        rng = np.random.default_rng(0)
        return {
            name: rng.normal(0.0, 0.1, size=tuple(int(d) for d in shape)).astype(np.float64)
            for name, shape in weight_shapes.items()
        }
    return {}


def _require_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool (True or False), got {type(value).__name__}: {value!r}")
    return value


class ArrangerMCPServer:
    """Stateful-free JSON-RPC 2.0 handler for Arranger FHE-DSL MCP tools."""

    def __init__(self, *, allowed_roots: list[Path] | None = None, allow_research_crypto: bool = False):
        self.allowed_roots = [Path(p).resolve() for p in (allowed_roots or [])]
        self.allow_research_crypto = _require_bool(allow_research_crypto, "allow_research_crypto")

    def _check_path(self, raw_path: str | None) -> Path | None:
        if not raw_path:
            return None
        resolved = Path(raw_path).expanduser().resolve()
        if self.allowed_roots and not any(
            resolved == root or root in resolved.parents for root in self.allowed_roots
        ):
            raise PermissionError(f"Path outside allowed MCP workspace roots: {raw_path}")
        return resolved

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "arranger_crypto_catalog":
            include_research = bool(args.get("include_research", False))
            profile_name = args.get("profile_name")
            if profile_name:
                spec = get_crypto_profile(profile_name)
                return {"profile": profile_name, "audit": audit_crypto_profile(spec)}
            return {"profiles": catalog_prompt_summary(include_research=include_research)}

        if name == "arranger_plan_hetero":
            from .hetero_plan import plan_hetero

            fields = _hetero_schema()["properties"]
            if "kind" not in args or any(k not in fields or v is None for k, v in args.items()):
                raise ValueError("expected kind and public planning parameters only")
            return plan_hetero(**args)

        if name == "arranger_intake_model":
            graph_dir = self._check_path(args.get("graph_dir"))
            if graph_dir is not None:
                from .intake.graph import Graph
                from .intake.coverage import report as coverage_report

                graph = Graph.load(graph_dir)
                return {
                    "name": graph.name,
                    "inputs": [{"name": n, "shape": list(graph.tensors[n].shape), "kind": graph.tensors[n].kind} for n in graph.inputs],
                    "outputs": list(graph.outputs),
                    "node_count": len(graph.nodes),
                    "weight_count": len(graph.weights),
                    "weight_shapes": {k: list(v.shape) for k, v in graph.weights.items()},
                    "coverage": coverage_report(graph),
                }
            model_path = self._check_path(args.get("model_path"))
            inputs_path = self._check_path(args.get("inputs_path"))
            out_dir = self._check_path(args.get("output_dir"))
            if not model_path or not inputs_path:
                raise ValueError("Provide either graph_dir or both model_path and inputs_path")
            from .analyzer import calibrate
            from .data.samples import read
            from .intake.probe import import_model

            imported = import_model(str(model_path), read(inputs_path))
            graph = imported.info.graph
            cal_x, _ = imported.samples.get("calibration")
            summary = calibrate(graph, cal_x)
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                graph.save(out_dir / "graph")
                (out_dir / "calibration.json").write_text(json.dumps(summary, indent=2) + "\n")
            return {
                "name": graph.name,
                "node_count": len(graph.nodes),
                "weight_count": len(graph.weights),
                "calibration_points": len(summary),
                "saved_dir": str(out_dir) if out_dir else None,
            }

        if name == "arranger_typecheck_dsl":
            source = args["program"]
            weights_npz = self._check_path(args.get("weights_npz"))
            if weights_npz is not None:
                with np.load(weights_npz, allow_pickle=False) as data:
                    wshapes = {k: tuple(data[k].shape) for k in data.files}
            else:
                raw_shapes = args.get("weight_shapes") or {}
                wshapes = {k: tuple(int(d) for d in v) for k, v in raw_shapes.items()}
            allow_research = _require_bool(
                args.get("allow_research_crypto", self.allow_research_crypto),
                "allow_research_crypto",
            )
            try:
                prog = parse(source)
            except PTDSLError as exc:
                return {"ok": False, "stage": "parse", "error": str(exc), "diagnostics": []}
            checked = check(prog, wshapes, allow_research_crypto=allow_research)
            diags = [
                {"code": d.code, "severity": d.severity, "line": d.lineno, "message": d.msg}
                for d in checked.diags
            ]
            crypto_audit = None
            if prog.header.crypto_profile:
                try:
                    crypto_audit = audit_crypto_profile(get_crypto_profile(prog.header.crypto_profile))
                except KeyError:
                    crypto_audit = None
            return {
                "ok": checked.ok,
                "stage": "typecheck",
                "header": {
                    "slots": prog.header.slots,
                    "refresh": prog.header.refresh,
                    "placement": prog.header.placement,
                    "crypto_profile": prog.header.crypto_profile,
                },
                "crypto_audit": crypto_audit,
                "diagnostics": diags,
            }

        if name == "arranger_param_search":
            source = args["program"]
            weights_npz = self._check_path(args.get("weights_npz"))
            weights = _load_weights(str(weights_npz) if weights_npz else None, args.get("weight_shapes"))
            require_128bit = _require_bool(args.get("require_128bit", True), "require_128bit")
            max_vram = args.get("max_vram_gib")
            candidates = args.get("candidates")
            return search_crypto_params(
                source,
                weights,
                candidates=candidates,
                require_128bit=require_128bit,
                max_vram_gib=float(max_vram) if max_vram is not None else None,
            )

        if name == "arranger_run_tuner":
            source = args["program"]
            weights_npz = self._check_path(args["weights_npz"])
            weights = _load_weights(str(weights_npz), None)
            prog = parse(source)
            # Lightweight offline depth/cost & parameter tightening recommendation.
            search_res = search_crypto_params(
                prog,
                weights,
                candidates=[args["crypto_profile"]] if args.get("crypto_profile") else None,
                require_128bit=True,
            )
            act_ops = [
                {
                    "id": op.id,
                    "line": op.lineno,
                    "kind": op.kind,
                    "fn": op.attrs.get("fn"),
                    "method": op.attrs.get("method"),
                    "deg": op.attrs.get("deg"),
                    "domain": op.attrs.get("domain"),
                }
                for op in prog.ops
                if op.kind in ("act", "softmax", "layernorm", "rmsnorm")
            ]
            return {
                "nonlinear_points": act_ops,
                "param_search_selected": search_res["selected"],
                "selected_source": search_res["selected_source"],
            }

        if name == "arranger_freeze_and_export":
            source = args["program"]
            weights_npz = self._check_path(args["weights_npz"])
            out_dir = self._check_path(args["output_dir"])
            bundle_name = args["name"]
            allow_research = _require_bool(
                args.get("allow_research_crypto", self.allow_research_crypto),
                "allow_research_crypto",
            )
            weights = _load_weights(str(weights_npz), None)
            prog = parse(source)
            checked = check(
                prog,
                {k: v.shape for k, v in weights.items()},
                allow_research_crypto=allow_research,
            )
            if not checked.ok:
                return {
                    "ok": False,
                    "stage": "typecheck",
                    "diagnostics": [
                        {"code": d.code, "severity": d.severity, "line": d.lineno, "message": d.msg}
                        for d in checked.diags
                        if d.severity == "error"
                    ],
                }
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "frozen_program.ptdsl").write_text(source)
            audit = None
            allow_boot = False
            if prog.header.crypto_profile:
                spec = get_crypto_profile(prog.header.crypto_profile)
                audit = audit_crypto_profile(spec)
                allow_boot = spec.supports_boot
                (out_dir / "crypto_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
            hefra_info = None
            if args.get("export_hefra", True):
                checkout_root = Path(__file__).resolve().parents[1]
                if str(checkout_root) not in sys.path:
                    sys.path.insert(0, str(checkout_root))
                try:
                    from hefra_arranger_bridge.exporter import export_ptdsl_program
                except ImportError as exc:
                    raise RuntimeError(
                        f"export_hefra=True requested, but hefra_arranger_bridge could not be imported "
                        f"from {checkout_root}: {exc}"
                    ) from exc

                bundle_dir = out_dir / "hefra_bundle"
                export_ptdsl_program(
                    source,
                    weights,
                    output_dir=bundle_dir,
                    name=bundle_name,
                    lazy_rescale=bool(args.get("lazy_rescale", True)),
                    allow_bootstrap=allow_boot,
                )
                manifest_path = bundle_dir / "layout_manifest.json"
                if not manifest_path.is_file():
                    raise RuntimeError(f"Hefra export did not generate {manifest_path}")
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                hefra_info = {
                    "exported": True,
                    "bundle_dir": str(bundle_dir),
                    "manifest_path": str(manifest_path),
                    "ring_degree": manifest["ring_degree"],
                    "slots": manifest["slots"],
                    "total_const_files": manifest["total_const_files"],
                    "max_depth": manifest["functions"][0]["max_depth"],
                }
            return {
                "ok": True,
                "frozen_program": str(out_dir / "frozen_program.ptdsl"),
                "crypto_audit": audit,
                "hefra_export": hefra_info,
            }

        raise KeyError(f"Unknown MCP tool: {name}")

    def handle_request(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request or notification."""
        msg_id = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}

        # Notifications have no id and expect no response.
        if msg_id is None and method and method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO,
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": _tool_definitions()}
            elif method == "tools/call":
                tool_name = params.get("name")
                arguments = params.get("arguments") or {}
                if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                    raise ValueError("tools/call requires string name and object arguments")
                payload = self._call_tool(tool_name, arguments)
                result = {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, default=str)}],
                    "structuredContent": payload,
                    "isError": False,
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        except Exception as exc:
            if method == "tools/call":
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": f"{type(exc).__name__}: {exc}"})}],
                        "isError": True,
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
            }

    def serve_stdio(self, stdin=None, stdout=None) -> int:
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        for raw_line in inp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            else:
                resp = self.handle_request(req)
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()
        return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", action="append", default=[], help="Restrict file paths to given roots")
    parser.add_argument("--allow-research-crypto", action="store_true")
    args = parser.parse_args(argv)
    server = ArrangerMCPServer(
        allowed_roots=[Path(p) for p in args.workspace_root],
        allow_research_crypto=args.allow_research_crypto,
    )
    return server.serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
