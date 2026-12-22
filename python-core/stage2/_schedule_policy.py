"""Versioned CUDA scheduling controls. No caller-specified tasks, edges or device ownership."""
from collections import Counter
from hashlib import sha256
import json

from . import _hds
from ._native_wire import slot_size

BOUNDS = {'prefetch_distance': (0, 64), 'collective_lookahead': (0, 64),
          'collective_index': (0, 16383), 'batch_limit': (1, _hds.MAX_ASYNC_RANGE)}


def validate_policy(policy):
    if policy is None:
        return {}
    if not isinstance(policy, dict) or type(policy.get('version')) is not int or policy['version'] != 1:
        raise ValueError('schedule_policy.version must be 1')
    if policy.get('scope') != 'inference':
        raise ValueError('schedule_policy.scope must be inference')
    keys = set(policy) - {'version', 'scope'}
    unknown = keys - BOUNDS.keys() - {'pair_gathers'}
    if unknown or not keys:
        raise ValueError(f'unknown or missing schedule_policy controls: {sorted(unknown)}')
    for k, (lo, hi) in BOUNDS.items():
        if k in policy and (type(policy[k]) is not int or not lo <= policy[k] <= hi):
            raise ValueError(f'schedule_policy.{k} must be an integer in [{lo}, {hi}]')
    if 'pair_gathers' in policy and type(policy['pair_gathers']) is not bool:
        raise ValueError('schedule_policy.pair_gathers must be boolean')
    if 'collective_index' in policy and 'collective_lookahead' not in policy:
        raise ValueError('schedule_policy.collective_index needs collective_lookahead')
    return dict(policy)


def validate_order(order, terminal, ranks, initialized):
    """Check the selected order before batching. HAL then checks SSA clocks and all alias hazards."""
    seen, readers, versions = {None}, {}, dict(initialized)
    ordinal = 0
    for i, task in enumerate(order):
        where = f'task {i} {task.kind} rank {task.rank}'
        if task in seen or any(dep not in seen for dep in task.waits):
            raise ValueError(f'{where}: cycle, duplicate or forward wait')
        seen.add(task)
        if task.kind in ('collective', 'transfer'):
            index = task.args[0].index if task.kind == 'collective' else task.args[0]
            if index != ordinal:
                raise ValueError(f'{where}: expected HCG group {ordinal}, got {index}')
            ordinal += 1
        if task.kind in ('collective', 'buffer_call'):
            if task.rank != -1:
                raise ValueError(f'{where}: expected a domain task')
        elif type(task.rank) is not int or not 0 <= task.rank < ranks:
            raise ValueError(f'{where}: invalid rank')
        if task.kind == 'load':
            slot, param = task.args
            key = task.rank, slot
            if key in initialized or key in readers and readers[key] not in task.waits:
                raise ValueError(f'{where}: slot {slot} reused before its last reader')
            versions[key] = param
        for slot, param in task.slots.items():
            key = task.rank, slot
            if versions.get(key) != param:
                raise ValueError(f'{where}: incorrect slot {slot} version for parameter {param}')
            readers[key] = task
    if any(task not in seen for task in terminal):
        raise ValueError('invalid terminal dependency')


def record_schedule(batches, terminal, sites, report, dump_dir):
    """Summarize the physical, post-batching DAG without sending it all over MCP."""
    ids = {None: -1}
    digest = sha256()
    counts, edges, largest, examples = Counter(), 0, 0, []
    stream = (dump_dir / 'tasks.jsonl').open('w', encoding='utf-8') if dump_dir is not None else None
    try:
        for i, task in enumerate(batches):
            ids[task] = i
            waits = [ids[d] for d in task.waits]
            edges += len(waits)
            counts[task.kind] += 1
            row = dict(id=i, kind=task.kind, rank=task.rank, waits=waits)
            if task.kind == 'dispatch':
                first, n = task.args
                largest = max(largest, n)
                row.update(first=first, count=n, first_kernel=sites[first][1].name, reads=task.slots)
            elif task.kind == 'load':
                row.update(slot=task.args[0], parameter=task.args[1])
            elif task.kind == 'collective':
                group, = task.args
                row.update(hcg=group.index, op=group.name, root=group.root)
            elif task.kind == 'transfer':
                row.update(hcg=task.args[0], src=task.args[1].src, dst=task.args[1].dst)
            else:
                row.update(args=task.args)
            line = json.dumps(row, separators=(',', ':')) + '\n'
            digest.update(line.encode())
            if stream is not None:
                stream.write(line)
            if len(examples) < 6:
                examples.append(row)
    finally:
        if stream is not None:
            stream.close()
    report.update(tasks=dict(counts), waits=edges, max_batch_sites=largest, terminal=[ids[t] for t in terminal],
                  tasks_sha256=digest.hexdigest(), examples=examples)


def check_ranges(infer, launches, batch_limit=None):
    """Measure the final VM dispatch ranges and hold each rank's submission to ``batch_limit``.

    HAL joins the equal-wait batches of different ranks into one VM command, so
    its count may exceed the limit. The runtime records and submits that range
    separately per (rank, queue): those submissions are what the limit bounds.
    """
    ranges = widest = crossing = largest = 0
    for op, *args in infer:
        if op != 'hal.dispatch_range_async':
            continue
        first, count = args[:2]
        submissions = Counter((rank, queue) for _, _, rank, queue in launches[first:first+count])
        (rank, _), sites = max(submissions.items(), key=lambda item: item[1])
        if batch_limit is not None and sites > batch_limit:
            raise ValueError(f'schedule_policy.batch_limit {batch_limit}: rank {rank} submits {sites} sites '
                             f'in the VM range at {first}')
        ranges += 1
        widest, largest = max(widest, count), max(largest, sites)
        crossing += len({rank for rank, _ in submissions}) > 1
    return dict(vm_ranges=ranges, vm_range_max_sites=widest, cross_rank_ranges=crossing,
                rank_submission_max_sites=largest)


def cuda_report(target, parameters, caps, init, infer, *, use_async, packed, launches, roots, workspace, persistent):
    """Account actual physical loads from the two VM command lists, after projection and packing."""
    ranks = len(target.devices)
    queues = set()
    def traffic(commands):
        totals = [0] * ranks
        for op, *args in commands:
            if op == 'param.load_slot':
                rank, param = 0, args[0]
            elif op in ('param.load_slot_async', 'param.load_slot_async_on'):
                rank, param = args[:2]
                queues.add(args[3] if op.endswith('_on') else int(target.limits.queues > 1))
            else:
                continue
            totals[rank] += slot_size(parameters[param], rank)
        return totals
    initial, steady = traffic(init), traffic(infer)
    mode = 'partial' if any(initial) and any(steady) else 'streaming' if any(steady) else 'resident'
    by_rank = Counter(row[2] if use_async else 0 for row in launches if not row[0])
    return dict(async_queues=use_async, pack_slabs=packed, param_copy_queues=sorted(queues),
                parameter_residency=mode, initialization_parameter_bytes=initial, steady_parameter_bytes=steady,
                slots=len(caps), slot_bytes=sum(caps), largest_slot_bytes=max(caps, default=0),
                parameter_scopes=dict(Counter(p['scope'] for p in parameters)),
                reserved_vram_per_rank=roots[0] + workspace + persistent + sum(caps),
                transport=target.transport, launches_per_rank=[by_rank[i] for i in range(ranks)],
                fused_pointwise_launches=sum(not row[0] and row[1].image == 1 for row in launches))
