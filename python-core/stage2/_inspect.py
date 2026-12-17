"""Read-only HFR0 directory/metadata inspection; never load an executable image.

The digests here check container integrity, not publisher trust or executable
legality. Only the runtime, with the caller's policy, can open a session.
"""
from hashlib import sha256
import json
from pathlib import Path
from struct import Struct, iter_unpack

from . import _hds

HEADER = Struct('<4sHHQQII32s')
TOC_ENTRY = Struct('<IIQQII32s')
TABLE_HEADER = Struct('<4sIII')  # HCG1 header
_KINDS = ('', 'PLAN_INDEX', 'PLAN_META', 'VM_CODE', 'IMPORTS', 'RODATA', 'EXEC_META',
          'CPU_ELF', 'CUDA_CUBIN', 'PARAM_INDEX', 'HOST_ELF')


def inspect_bundle(path):
    """Return a JSON-serializable report, with plans in PLAN_INDEX order."""
    data = memoryview(Path(path).read_bytes())
    if len(data) < HEADER.size:
        raise ValueError('truncated HFR0 header')
    magic, major, minor, size, off, count, flags, digest = HEADER.unpack_from(data)
    if (magic, major, minor, size, flags) != (b'HFR0', 1, 0, len(data), 0):
        raise ValueError('invalid HFR0 header')
    end = off + count * TOC_ENTRY.size
    if not (0 < count <= 65536 and HEADER.size <= off and off % 8 == 0 and end <= size):
        raise ValueError('invalid HFR0 TOC range')
    directory = data[off:end]
    if sha256(directory).digest() != digest:
        raise ValueError('TOC SHA-256 mismatch')

    toc, sections = [], {}
    ranges = [(0, HEADER.size), (off, end)]
    for kind, ident, start, length, align, flags, digest in TOC_ENTRY.iter_unpack(directory):
        if not (0 < kind < len(_KINDS) and ident and ident not in sections and not flags
                and align and not align & (align-1) and start % align == 0
                and HEADER.size <= start <= start + length <= size):
            raise ValueError('invalid HFR0 TOC entry')
        ranges.append((start, start + length))
        sections[ident] = (_KINDS[kind], data[start:start+length])
        toc.append(dict(kind=_KINDS[kind], id=ident, offset=start, length=length,
                        alignment=align, sha256=digest.hex()))
    last = 0
    for start, end in sorted(ranges):
        if start < last or any(data[last:start]):
            raise ValueError('overlapping sections or nonzero padding')
        last = end
    if last != size:
        raise ValueError('unassigned trailing bytes')
    for record in toc:
        if sha256(sections[record['id']][1]).hexdigest() != record['sha256']:
            raise ValueError('section SHA-256 mismatch')

    def section(ident, kind):
        if type(ident) is not int or ident not in sections or sections[ident][0] != kind:
            raise ValueError(f'invalid {kind} reference')
        return sections[ident][1]

    def metadata(ident, kind):
        payload = section(ident, kind)
        if len(payload) > 16 << 20:
            raise ValueError(f'oversized {kind} metadata')
        record = json.loads(bytes(payload))
        if not isinstance(record, dict):
            raise ValueError(f'expected {kind} JSON object')
        return record

    indices = [payload for kind, payload in sections.values() if kind == 'PLAN_INDEX']
    if len(indices) != 1 or not 0 < len(indices[0]) <= 4 * count or len(indices[0]) % 4:
        raise ValueError('invalid PLAN_INDEX')
    plans = {}
    for ident, in iter_unpack('<I', indices[0]):
        if str(ident) in plans:
            raise ValueError('duplicate plan in PLAN_INDEX')
        plan = metadata(ident, 'PLAN_META')
        try:
            if section(plan['vm_code_id'], 'VM_CODE')[:4] != b'HVM1':
                raise ValueError('expected HVM1 bytecode')
            executions = {str(i): metadata(i, 'EXEC_META') for i in plan['exec_meta_ids']}
            params = metadata(plan['param_index_id'], 'PARAM_INDEX') if 'param_index_id' in plan else None
            resources = plan.get('resources', {})
            if not isinstance(resources, dict):
                raise ValueError('invalid plan resources')
            report = dict(metadata=plan, vm_format='HVM1', executables=executions, param_index=params,
                          logical_ranks=resources.get('logical_ranks', [0]), transport=resources.get('transport'),
                          dispatch_version=None, collective_format=None, collective_version=None, collective_groups=0,
                          transfer_count=0, reduce_scatter_count=0)
            if 'host_imports' in plan:
                hosts = {}
                records = plan['host_imports']
                if not isinstance(records, list) or len(records) > 64:
                    raise ValueError('invalid host binding records')
                for record in records:
                    symbol, entry, image = record['import'], record['entry'], record['image_id']
                    if not isinstance(symbol, str) or not isinstance(entry, str) or symbol in hosts:
                        raise ValueError('invalid or duplicate host binding')
                    section(image, 'HOST_ELF')
                    hosts[symbol] = dict(entry=entry, image_id=image)
                report.update(host_imports=hosts, dispatch_sites=0)
                if 'host_buffer_sites' in plan:
                    sites = plan['host_buffer_sites']
                    if not isinstance(sites, list) or not 1 <= len(sites) <= 8192 or not all(
                            isinstance(s, dict) and s.get('version') in (2, 3) and isinstance(s.get('import'), str)
                            for s in sites):
                        raise ValueError('invalid buffer call sites')
                    report['buffer_calls'] = [s['import'] for s in sites]
            if 'dispatch_table_id' in plan:
                table = section(plan['dispatch_table_id'], 'RODATA')
                version, sites, descriptors, _ = _hds.layout(table)
                report.update(dispatch_format='HDS1', dispatch_version=version, dispatch_sites=sites,
                              dispatch_descriptors=descriptors, dispatch_bytes=len(table))
            if 'collective_table_id' in plan:
                table = section(plan['collective_table_id'], 'RODATA')
                if len(table) < TABLE_HEADER.size:
                    raise ValueError('truncated HCG1 collective table')
                magic, version, flags, groups = TABLE_HEADER.unpack_from(table)
                if (magic, flags) != (b'HCG1', 0) or version not in (1, 2) or not 0 < groups <= 16384:
                    raise ValueError('invalid HCG1 collective header')
                pos = TABLE_HEADER.size
                for _ in range(groups):
                    if len(table) - pos < 24:
                        raise ValueError('truncated HCG1 record')
                    op, _, limbs, _ = Struct('<4I').unpack_from(table, pos)
                    if version == 2 and op == 5:
                        report['transfer_count'] += 1
                        pos += 48
                    elif op in (1, 2, 3, 4) or version == 2 and op == 6:
                        report['reduce_scatter_count'] += int(op == 6)
                        pos += 24 * (1 + len(report['logical_ranks'])) + (8 * limbs if op in (3, 6) else 0)
                        pos += 8 if op == 6 else 0
                    else:
                        raise ValueError('unknown HCG1 record')
                if pos != len(table):
                    raise ValueError('invalid HCG1 table length')
                report.update(collective_format='HCG1', collective_version=version, collective_groups=groups)
            plans[str(ident)] = report
        except (KeyError, TypeError) as exc:
            raise ValueError('invalid plan metadata') from exc
    return dict(magic='HFR0', version=[major, minor], file_bytes=size, toc_count=count, toc=toc, plans=plans)
