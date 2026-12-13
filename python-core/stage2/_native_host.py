"""Link a Stage 1 host pipeline against explicit rank-one f64 view contracts."""
from ..stage1._native_data import _host_manifest
from ._native_math import require

SUMMARY = 'ext_hefra_host_summary_l2_stats'


def host_abi(pipeline, name, nct, summary, host_view_contracts, nresults=1):
    """Return all ciphertexts in FHE result order, then an optional host vector.

    Stage 1 host.ext_call intentionally does not infer shapes. An extension
    requires an explicit (input words, result words) contract or the known
    summary contract. Validate the entire wiring before emitting any calls.
    Multiple unary extensions can share, fan out or chain their results.
    """
    require(type(nresults) is int and nresults > 0, 'expected a positive ciphertext result count')
    require(summary is None or type(summary) is bool, 'include_host_summary must be boolean')
    contracts = dict(host_view_contracts or {})
    require(SUMMARY not in contracts or tuple(contracts[SUMMARY]) == (3, 3), 'incorrect summary ABI')
    contracts[SUMMARY] = (3, 3)
    if not pipeline:
        n = nct + bool(summary)
        ops = [dict(op='fhe_call', callee=name, operands=[dict(value=i) for i in range(nct)],
                    results=list(range(n, n+nresults)))]
        if summary:
            ops.append(dict(op='ext_call', callee=SUMMARY, operands=[dict(value=nct)],
                            results=[n+nresults], side_effect='io'))
        pipeline = dict(name=name, inputs=[f'arg{i}' for i in range(n)], ops=ops,
                        returns=[dict(value=i) for op in ops for i in op['results']])
    _host_manifest(pipeline)
    n = len(pipeline['inputs'])
    ext = n == nct + 1
    require(n in (nct, nct+1) and (summary is None or summary == ext), 'unsupported host input signature')
    shapes, ct_results = {}, None
    for op in pipeline['ops']:
        require(all('value' in arg for arg in op['operands']), 'M0 host calls require SSA arguments')
        args = [arg['value'] for arg in op['operands']]
        if op['op'] == 'fhe_call':
            require(op['callee'] == name and ct_results is None and len(args) == nct and all(i < nct for i in args),
                    'unknown FHE host entry or ciphertext port contract')
            require(len(op['results']) == nresults, 'incorrect FHE ciphertext result count')
            ct_results = op['results']
        else:
            require(len(op['results']) == 1, 'M0 host extensions require one result')
            result, = op['results']
            symbol = op['callee']
            require(ext and symbol.startswith(('ext_', 'bench_', 'example_')) and symbol in contracts,
                    f'no host view contract for {symbol}')
            a, b = contracts[symbol]
            require(all(type(k) is int and 0 < k <= (64 << 20)//8 for k in (a, b)) and len(args) == 1,
                    'expected a rank-one f64 host contract')
            src, = args
            if src == nct:
                shapes.setdefault(src, a)
            require(shapes.get(src) == a, 'extension input shape mismatch or ciphertext used as host data')
            shapes[result] = b
    returns = pipeline['returns']
    host_result = returns[-1].get('value') if ext and returns else None
    require(ct_results is not None and len(returns) == nresults+ext and
            list(returns[:nresults]) == [dict(value=i) for i in ct_results] and
            (not ext or host_result in shapes and host_result != nct), 'incorrect host pipeline return signature')
    return pipeline, contracts, ext
