"""Pass 2.4a. Exact encoding is cut at the reference encoder's integer output.

The frontend adapter supplies ``coefficients`` or a ``reference_encoder`` that
returns the rounded arbitrary-precision vector for a frozen encode. Online
contracts come from the selected backend, not from the performance profile.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import math
import struct

from .ir import Buffer, FlowOp, launch, require, verify_scale


ROUTES = ("offline_rns", "coeff_gpu", "online_gpu")


def fits_i64(values):
    return all(type(v) is int and -(1 << 63) <= v <= (1 << 63) - 1 for v in values)


def ntt_residues(coeffs, modulus, psi):
    """Negacyclic forward NTT, natural coefficients -> bit-reversed residues."""
    N = len(coeffs)
    require(N and N & (N - 1) == 0 and type(psi) is int and 0 < psi < modulus and
            pow(psi, N, modulus) == modulus - 1, "invalid primitive 2N-th root")
    values, twist = [], 1
    for c in coeffs:
        values.append(c * twist % modulus)
        twist = twist * psi % modulus
    length = N
    while length > 1:
        half, root = length // 2, pow(psi, 2*N//length, modulus)
        for start in range(0, N, length):
            w = 1
            for k in range(start, start + half):
                a, b = values[k], values[k + half]
                values[k], values[k + half] = (a + b) % modulus, (a - b) * w % modulus
                w = w * root % modulus
        length = half
    return values


@dataclass(frozen=True)
class OnlineContract:
    """Audited error envelope at this N/scale for inputs up to max_abs_bound.

    Integer identity must name the same deterministic implementation across
    all encoding cards, including FFT/tables, rounding and integer range.
    """
    E_enc: float
    logN: int
    scale_bits: str
    max_abs_bound: float
    integer_identity: str
    workspace: int
    raw_bytes: int


def _nonnegative(x):
    return type(x) in (int, float) and 0 <= x <= 1.7976931348623157e308 and math.isfinite(x)


def plan_plain_encoding(flow, query, program, *, policy="auto", overrides=None,
                        reference_encoder=None, coeff_devices=None, online_contracts=None):
    """Materialize only selected representations. Returns Flow with no logical encodes.

    online_contracts maps (plaintext ID, device) to audited OnlineContract.
    ``coeff_devices`` is the set of devices for which mod_q + NTT is available.
    Missing cost calibration never grants legality; if all legal costs are
    unavailable the exact offline baseline wins ties (recorded in metadata).
    """
    require(policy in (*ROUTES, "auto"), "unknown plaintext encoding policy")
    overrides, online_contracts = overrides or {}, online_contracts or {}
    gpus = {d.id for d in query.devices() if d.backend == "cuda"}
    coeff_devices = set(coeff_devices) if coeff_devices is not None else gpus
    elem, fmt, N = flow.metadata["elem_bytes"], flow.metadata["residue_format"], 1 << program.logN
    host = flow.metadata["host"]
    table = {b.name: b for b in flow.inputs}
    table.update((b.name, b) for op in flow.ops for b in op.outputs)
    groups = defaultdict(list)
    for i, op in enumerate(flow.ops):
        if op.op == "flow.encode_plain":
            groups[op.attrs["plaintext"]].append(i)
    require(set(overrides) <= groups.keys(), "unknown plaintext encoding override")
    replacements, aliases, blobs, decisions = {}, {}, dict(flow.param_blobs), {}
    prepared = {}

    def materialize(data, scope, b, descriptor):
        key = sha256(data).hexdigest()
        blobs[scope, key] = data
        descriptor = descriptor | {"sha256": key, "byte_length": len(data)}
        return FlowOp("flow.param.ref", (), (b,), b.device,
                      dict(scope=scope, key=key, spans=((0, len(data), 0),), descriptor=descriptor))

    for name, positions in groups.items():
        ops = [flow.ops[i] for i in positions]
        a = ops[0].attrs
        const, bits = a["is_const"], a["scale_bits"]
        verify_scale(bits)
        requested = overrides.get(name, policy)
        require(requested in (*ROUTES, "auto"), "unknown plaintext encoding override")
        descriptor = dict(context_id=program.context_id, encoder_convention=program.encoder_convention,
                          scale_bits=bits, slot_map=a.get("slot_map", "default"))
        raw = a.get("raw") if const else None
        raw_id = sha256(raw).hexdigest() if isinstance(raw, bytes) else a.get("sha256")
        if isinstance(raw, bytes) and "sha256" in a:
            require(raw_id == a["sha256"], f"{name}: raw content ID mismatch")
        contracts = [online_contracts.get((name, op.device)) for op in ops]
        allowance, bound = a.get("E_enc_allow"), a.get("max_abs_bound")
        online_ok = _nonnegative(allowance) and _nonnegative(bound)
        for c, op in zip(contracts, ops):
            source_size = len(raw) if isinstance(raw, bytes) else (table[op.inputs[0]].size if not const else -1)
            online_ok = (online_ok and op.device in gpus and isinstance(c, OnlineContract) and c.logN == program.logN
                         and c.scale_bits == bits and _nonnegative(c.max_abs_bound) and c.max_abs_bound >= bound
                         and _nonnegative(c.E_enc) and c.E_enc <= allowance and bool(c.integer_identity)
                         and type(c.workspace) is int and c.workspace >= 0 and c.raw_bytes == source_size == 4*N
                         and c.workspace + op.outputs[0].size + source_size <= query.device_limits(op.device).memory_bytes)
        online_ok = online_ok and len({c.integer_identity for c in contracts}) == 1
        coeffs = a.get("coefficients") if const else None
        if const and coeffs is None and reference_encoder is not None and not (requested == "online_gpu" and online_ok):
            coeffs = reference_encoder(a, program)
        if coeffs is not None:
            coeffs = tuple(coeffs)
            require(len(coeffs) == N and all(type(v) is int for v in coeffs), "reference encoder must return N exact integers")
        offline_ok = coeffs is not None and all(q in program.roots for op in ops for q in op.outputs[0].basis)
        i64_ok = coeffs is not None and fits_i64(coeffs)
        coeff_ok = i64_ok and all(op.device in coeff_devices and 8*N + op.outputs[0].size <=
                                  query.device_limits(op.device).memory_bytes for op in ops)
        def prep_key(op, candidate, contract):
            b, = op.outputs
            return (raw_id, a.get('dtype'), tuple(a.get('shape', ())),
                    coeffs if raw_id is None and const else None, op.inputs, bits,
                    repr(descriptor["slot_map"]), b.device, b.basis, b.batch, candidate,
                    contract.integer_identity if candidate == "online_gpu" else None)

        costs, diagnostic = {}, None
        if not const:
            require(online_ok, f"{name}: dynamic encoding requires an audited E_enc <= E_enc_allow contract")
            route = "online_gpu"
        elif requested == "coeff_gpu":
            require(i64_ok, f"{name}: exact coefficient outside signed i64 range or missing")
            require(coeff_ok, f"{name}: coeff_gpu unavailable")
            route = requested
        elif requested == "offline_rns":
            require(offline_ok, f"{name}: missing reference coefficients or NTT roots")
            route = requested
        elif requested == "online_gpu" and online_ok:
            route = requested
        elif coeffs is not None and not i64_ok:
            require(offline_ok, f"{name}: offline_rns fallback unavailable")
            route, diagnostic = "offline_rns", "coefficient exceeds signed i64"
        elif requested == "online_gpu":
            require(offline_ok or coeff_ok, f"{name}: no exact fallback for failed online contract")
            route = "offline_rns" if offline_ok else "coeff_gpu"
            diagnostic = "online encoding contract not satisfied"
        else:
            legal = dict(zip(ROUTES, (offline_ok, coeff_ok, online_ok)))
            for candidate, ok in legal.items():
                if not ok:
                    continue
                timings, seen = [], set()
                for i, op, contract in zip(positions, ops, contracts):
                    key = prep_key(op, candidate, contract)
                    if key in seen or key in prepared and prepared[key][1] < i:
                        continue
                    seen.add(key)
                    b, = op.outputs
                    size = dict(offline_rns=b.size, coeff_gpu=8*N, online_gpu=4*N)[candidate]
                    move = query.estimate_move_us(host, b.device, size)
                    kernel = (0 if candidate == "offline_rns" else query.estimate_kernel_us(
                        b.device, candidate, len(b.basis), program.logN))
                    timings.append(move + kernel)
                costs[candidate] = sum(timings)
            require(costs, f"{name}: no legal encoding route")
            route = "offline_rns" if a.get("resident") and offline_ok else min(costs, key=costs.get)
        counts = defaultdict(int)
        for i, op, contract in zip(positions, ops, contracts):
            b, = op.outputs
            identity = prep_key(op, route, contract)
            if identity in prepared and prepared[identity][1] < i:
                aliases[b.name] = prepared[identity][0]
                replacements[i] = []
                continue
            prepared[identity] = b.name, i
            counts[b.device] += 1
            out = []
            if route == "offline_rns":
                code = "<I" if elem == 4 else "<Q"
                data = b"".join(struct.pack(code, x) for p in b.basis for x in
                                ntt_residues(coeffs, program.primes[p], program.roots[p])) * b.batch
                out.append(materialize(data, "pt", b, descriptor | dict(ordered_prime_ids=b.basis,
                                                                        domain="ntt", residue_format=fmt)))
            else:
                input_size = 8*N if route == "coeff_gpu" else 4*N
                src = Buffer(f"{b.name}.enc_input", b.device, input_size)
                if route == "coeff_gpu":
                    out.append(materialize(struct.pack(f"<{N}q", *coeffs), "coeff", src, descriptor |
                                           {"format": "i64_le"}))
                elif const:
                    out.append(materialize(raw, "raw", src, {"format": a.get("dtype", "raw4N")}))
                else:
                    orig = table[op.inputs[0]]
                    if orig.device == b.device:
                        src = orig
                    else:
                        out.append(FlowOp("flow.tensor.transfer", (orig.name,), (src,), b.device, {"route": "h2d"}))
                workspace = contract.workspace if route == "online_gpu" else 0
                attrs = dict(kernel=route, binding_format=fmt, basis=b.basis, scale_bits=bits,
                             workspace=workspace, workspace_kind="transient", **launch(b.size//elem))
                if route == "online_gpu":
                    attrs.update(E_enc=contract.E_enc, E_enc_allow=allowance,
                                 integer_identity=contract.integer_identity)
                out.append(FlowOp("flow.dispatch", (src.name,), (b,), b.device, attrs))
            replacements[i] = out
        if costs and not math.isfinite(costs[route]):
            diagnostic = "selected without finite cost calibration"
        decisions[name] = dict(route=route, requested=requested, is_const=const, preparations=dict(counts),
                               cost_us={k: v if math.isfinite(v) else None for k, v in costs.items()},
                               diagnostic=diagnostic)
    ops = [replace(op, inputs=tuple(aliases.get(n, n) for n in op.inputs))
           for i, old in enumerate(flow.ops) for op in replacements.get(i, [old])]
    return replace(flow, ops=ops, outputs=tuple(aliases.get(n, n) for n in flow.outputs),
                   metadata=flow.metadata | {"encoding_routes": decisions}, param_blobs=blobs)
