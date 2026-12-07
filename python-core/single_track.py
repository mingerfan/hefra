"""S0: one native MLIR program, from traced ciphertext ops to a standalone CPU bundle.

Select upstream ``func,arith`` and register any experimental passes before Stage 1.
Stage 1 is logical: the same bytecode can be deployed with either physical word size.
Stage 2 requires a native Linux C compiler; serving the bundle does not.
"""

from hashlib import sha256
import json
from pathlib import Path
import platform
import struct
import sys

from .dsl.native import Ciphertext
from .mlir import create_context, dialect_module, ir, passmanager
from ._single_track_lower import contracts, layout, lower
from ._single_track_emit import compile_elf, emit_vm
from ._single_track_runtime import run_self_describing_bundle, serialize_sections


__all__ = ['build_fhe_demo_module', 'compile_stage1', 'compile_stage2_cpu', 'run_self_describing_bundle']


def _attr(value):
    if isinstance(value, dict):
        return ir.DictAttr.get({key: _attr(v) for key, v in value.items()})
    if isinstance(value, (list, tuple)):
        return ir.ArrayAttr.get([_attr(v) for v in value])
    if isinstance(value, str):
        return ir.StringAttr.get(value)
    if type(value) is int:
        return ir.IntegerAttr.get(ir.IntegerType.get_signless(64), value)
    if type(value) is float:
        return ir.FloatAttr.get_f64(value)
    raise TypeError(f'unsupported crypto_context value: {value!r}')


def build_fhe_demo_module(ctx_spec, *, with_double_neg=True) -> ir.Module:
    """Trace (-(-a)) + (-b) at the last catalogued level of a crypto-context dict."""
    with create_context(), ir.Location.unknown():
        module = ir.Module.create()
        spec = _attr(ctx_spec)
        module.operation.attributes['fhe.crypto_context'] = ir.Attribute.parse(f'#fhe.crypto_context<{spec}>')
        level = len(spec['basis_at_level']) - 1
        ty = ir.Type.parse(f'!fhe.ct<ctx=@ctx, keyset=@ks, level={level}, ncomp=2, scale=1.0:f64>')
        func = dialect_module('func')
        with ir.InsertionPoint(module.body):
            block = func.FuncOp('demo', ([ty, ty], [ty])).add_entry_block()
        with ir.InsertionPoint(block):
            a, b = map(Ciphertext, block.arguments)
            result = (-(-a) if with_double_neg else a) + (-b)
            func.ReturnOp([result.value])
        module.operation.verify()
        return module


def _run(module, passes):
    pm = passmanager.PassManager.parse(f"builtin.module({','.join(passes)})")
    pm.run(module.operation)
    module.operation.verify()


def _json(obj):
    return json.dumps(obj, separators=(',', ':'), sort_keys=True).encode()


def _interface(module, bytecode):
    fn, = module.body.operations
    return dict(version=1, entry=fn.attributes['sym_name'].value,
                signature=str(fn.attributes['function_type'].value), sha256=sha256(bytecode).hexdigest())


def compile_stage1(module, out_s1_dir, *, extra_passes=()) -> Path:
    """Transform *this module* in place. Return the directory containing verified RNS bytecode."""
    directory = Path(out_s1_dir)
    with module.context:
        module.operation.verify()
        _run(module, (*extra_passes, 'hefra-verify-fhe-crypto-contract', 'hefra-convert-fhe-to-rns'))
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'program.rns.mlirbc'
        with path.open('wb') as f:
            module.operation.write_bytecode(f)
        (directory / 'interface.json').write_bytes(_json(_interface(module, path.read_bytes())))
    return directory


def _reload_flow(directory):
    """No live Stage 1 context crosses this boundary."""
    directory = Path(directory)
    data = (directory / 'program.rns.mlirbc').read_bytes()
    if not data.startswith(b'ML\xefR'):
        raise ValueError('expected MLIR bytecode')
    with create_context():
        module = ir.Module.parse(data)
        _run(module, ['hefra-verify-rns-artifact'])
        if json.loads((directory / 'interface.json').read_bytes()) != _interface(module, data):
            raise ValueError('Stage 1 interface/bytecode mismatch')
        module.operation.attributes['flow.affinity'] = ir.Attribute.parse('#flow.device_affinity<@cpu0, [0]>')
        _run(module, ['hefra-flow-fuse-pointwise'])
        return module


def compile_stage2_cpu(s1_dir, out_hefra_path, *, include_host_summary=True, residue_format='canonical_u64_le') -> Path:
    """Verify and compile a saved S1; emit one HFR0 file with HVM1, HIM1 and linked CPU images."""
    widths = {'canonical_u32_le': (4, 1), 'canonical_u64_le': (8, 2)}
    if residue_format not in widths:
        raise ValueError(f'unsupported residue format: {residue_format}')
    word_bytes, fmt = widths[residue_format]
    arch = platform.machine()
    if sys.platform != 'linux' or arch not in ('x86_64', 'aarch64'):
        raise ValueError('S0 supports native Linux ELF on x86_64 and aarch64')
    target = int.from_bytes(sha256(f'{arch}-linux-gnu\0compiler-default'.encode()).digest()[:8], 'little')
    flow = _reload_flow(s1_dir)
    with flow.context:
        degree, moduli = layout(flow, word_bytes)
        _, hal, vm = lower(flow, word_bytes=word_bytes, include_host_summary=include_host_summary)
        code, imports = emit_vm(vm)
        sections = [(1, 1, struct.pack('<I', 2)), (3, 3, code), (4, 4, imports)]
        common = dict(version=1, feature_bits='0', residue_format=residue_format)
        image_ids, exec_ids = {}, []
        launches = list(contracts(hal))
        # IDs 1..4 are fixed host sections. Each dispatch gets a separate
        # EXEC_META / HCL1 but equivalent executable symbols share one ELF.
        next_id = 1 + max(row[0] for row in launches)
        for ident, symbol, entry, grid, block, shared, queue, spans in launches:
            if symbol not in image_ids:
                exe = ir.SymbolTable(flow.operation)[symbol]
                elf = compile_elf(exe, degree=degree, moduli=moduli, word_bytes=word_bytes, target_hash=target)
                image_ids[symbol] = next_id
                sections.append((7, next_id, elf))
                next_id += 1
            name = entry.encode('ascii')
            launch = struct.pack('<4sIQ10I', b'HCL1', 1, target, *grid, *block, shared, queue, 0, len(spans))
            launch += b''.join(struct.pack('<IIQQQQII', 0, fmt, off, size, size, 0, 0, 0) for off, size in spans)
            launch += bytes([len(name)]) + name
            meta = dict(common, cpu_launch_id=next_id, image_id=image_ids[symbol])
            sections.extend([(5, next_id, launch), (6, ident, _json(meta))])
            next_id += 1
            exec_ids.append(ident)
        resources = dict(device_kind='cpu', target_sm=0, arena_alignment=64,
                         arena_bytes=str(6 * degree * len(moduli) * word_bytes), workspace_bytes='0',
                         event_capacity=8, queue_count=1 + max(row[6] for row in launches),
                         staging_chunks=0, staging_chunk_bytes='0')
        sections.append((2, 2, _json(dict(common, numerical_status='Unknown', resources=resources,
                                           imports_id=4, vm_code_id=3, exec_meta_ids=exec_ids))))
        bundle = serialize_sections(sections)
    path = Path(out_hefra_path)
    path.write_bytes(bundle)
    return path
