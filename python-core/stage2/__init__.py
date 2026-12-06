"""Stage 2 AOT planner entry points (no runtime or native bindings required)."""
from .bundle_emit import inspect_bundle, lower_to_hal, lower_to_vm, read_bundle, write_bundle
from .encode_plan import OnlineContract, plan_plain_encoding
from .fusion import fuse_pointwise
from .ir import CompileError, RnsOp, RnsProgram, Tensor
from .scheduler import schedule
from .sharding import Evk, KernelProvider, inject_topology, lower_to_flow


def compile_plan(program, query, *, sharding=None, encoding=None, scheduling=None):
    """Lower a verified Stage 1 adapter input to a packed Stream Plan.

    Native code linking is separate (``write_bundle(..., native_link=...)``).
    The returned ``param_blobs`` are the derived immutable ParamStore entries
    keyed by (scope, content ID), not sections to embed in the bundle.
    """
    flow = lower_to_flow(program, query, **(sharding or {}))
    flow = fuse_pointwise(flow)
    flow = plan_plain_encoding(flow, query, program, **(encoding or {}))
    return schedule(flow, query, **(scheduling or {}))


__all__ = ["CompileError", "Evk", "KernelProvider", "OnlineContract", "RnsOp", "RnsProgram", "Tensor",
           "compile_plan", "fuse_pointwise", "inject_topology", "inspect_bundle", "lower_to_flow",
           "lower_to_hal", "lower_to_vm", "plan_plain_encoding", "read_bundle", "schedule", "write_bundle"]
