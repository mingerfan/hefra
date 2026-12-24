"""Fixed U4 rule baseline for the normalized token/attention graph."""

import json
import math
import re
from functools import lru_cache


RELATIVE_TARGET = 1e-3
NEWTON_DEGREES = (7,15,31)
MAX_NEWTON_ITERS = 5
EXTENDED_MAX_NEWTON_ITERS = 10
INV_BUDGETS = (0.5, 0.25, 0.1)


class ApproximationLimitError(ValueError):
    """The U4 §11.2 finite choices do not meet the requested error."""

    def __init__(self, key, report):
        self.key, self.report = key, report
        super().__init__(f'{key}: no permitted {report["fn"]} approximation meets '
                         f'relative error {report["target"]}; see candidate evidence')


def _relative_profile(fn, degree, domain, fit='absolute'):
    import numpy as np
    from ..kernels import approx
    from ..kernels.poly import cheb_eval
    from ..backends import CountBackend
    lo,hi=domain;half=(hi-lo)/2;mid=(hi+lo)/2
    c=approx.remez(fn,degree,domain,fit=fit)
    from .approximation_failures import require_finite
    require_finite(c,'coefficients')
    # Include the real stationary points of the relative-error function,
    # endpoints, and uniform/geometric grids. A failing point is a concrete
    # witness; these finite evaluations are recorded as numerical evidence.
    ch=np.polynomial.chebyshev
    coordinate=np.array([mid,half]);derivative=ch.chebder(c)
    if fn=='inv':
        stationary=ch.chebder(ch.chebmul(coordinate,c))
    elif fn=='rsqrt':
        stationary=ch.chebadd(half*c,2*ch.chebmul(coordinate,derivative))
    else:
        stationary=ch.chebsub(derivative,half*c)
    roots=ch.chebroots(stationary)
    roots=roots[np.isreal(roots)].real
    roots=roots[(roots>=-1)&(roots<=1)]
    grid=np.linspace(lo,hi,2**16+1)
    if lo>0:grid=np.concatenate((grid,np.geomspace(lo,hi,2**16+1)))
    grid=np.unique(np.concatenate((grid,mid+half*roots)))
    y0=cheb_eval(None,grid*(2/(hi-lo))-(hi+lo)/(hi-lo),c)
    z=y0/(np.exp(grid) if fn=='exp' else 1/grid if fn=='inv' else 1/np.sqrt(grid))
    error=np.abs(1-z);index=int(np.argmax(error))
    require_finite(z,'relative values')
    require_finite(error,'relative errors')
    backend=CountBackend(8)
    base=approx.evaluate(backend,backend.input(0),fn,'remez',domain,c).depth
    evidence=dict(degree=degree,fit=fit,relative_error=float(error[index]),depth=base,
                  minimum_initial_z=float(z.min()),maximum_initial_z=float(z.max()),
                  diagnostic_points=int(grid.size),
                  witness=dict(x=float(grid[index]),value=float(y0[index]),relative_error=float(error[index])),
                  fitting=approx.remez_report(fn,degree,domain,fit=fit))
    return evidence,z


def inverse_theory(domain,target=RELATIVE_TARGET):
    """A1 §1.8 stable diagnostics, independent of candidate selection."""
    lo,hi=map(float,domain)
    ratio=hi/lo if lo!=0 else None
    result=dict(domain=domain,ratio=ratio if ratio is not None and math.isfinite(ratio) else None,
        optimal_constant_newton_iters=None,relative_minimax_polynomial_degree=None,approximate=False,
        polynomial_formula='ceil(acosh(1/target)/log1p(e+sqrt(e*(2+e))))-1; e=2/(r-1)',
        newton_formula='0 if q<=target else ceil(log2(-log(target))-log2(-log1p(-2/(r+1))))',
        note='与原式数学等价；理论诊断只做记录，不参与选择')
    if lo<=0:result['reason']='nonpositive lower bound'
    elif ratio is None or not math.isfinite(ratio):result['reason']='ratio not finite'
    elif ratio<=1:result['reason']='ratio <= 1'
    else:
        log_q=math.log1p(-2/(ratio+1))
        iterations=0 if log_q<=math.log(target) else math.ceil(math.log2(-math.log(target))-math.log2(-log_q))
        e=2/(ratio-1)
        acosh_ratio=math.log1p(e+math.sqrt(e*(2+e)))
        degree=math.ceil(math.acosh(1/target)/acosh_ratio)-1
        result.update(optimal_constant_newton_iters=iterations if iterations<=2**53 else float(iterations),
                      relative_minimax_polynomial_degree=degree if degree<=2**53 else float(degree),
                      approximate=iterations>2**53 or degree>2**53)
    return result


@lru_cache(maxsize=128)
def _select_approximation(fn,domain,target,exp_ladder,reject_degenerate=False):
    import numpy as np
    from .tuner import LADDER
    from ..kernels import approx
    from .approximation_failures import NUMERICAL_ERRORS,failure as numerical_failure
    degrees=(15,31,63) if fn=='exp' and not exp_ladder else tuple(sorted(d for d in LADDER if d<=63))
    candidates=[];extended_candidates=[];profiles={}
    for fit in ('absolute','relative'):
        for degree in degrees:
            try:profile,z=_relative_profile(fn,degree,domain,fit)
            except NUMERICAL_ERRORS as exc:
                if reject_degenerate:
                    failure=numerical_failure(exc,degree=degree,domain=domain)
                elif isinstance(exc,approx.ApproximationError):
                    failure=dict(reason='nonconvergent',iterations=exc.iterations,
                                 max_error=exc.max_error,abs_E=abs(exc.error_amplitude),
                                 history=exc.history,degree=degree,domain=domain)
                else:raise
                profiles[fit,degree]=(None,failure)
                candidates.append(dict(method='remez',fit=fit,deg=degree,feasible=False,**failure))
                continue
            profiles[fit,degree]=(profile,z)
            candidates.append(dict(method='remez',fit=fit,deg=degree,depth=profile['depth'],
                                   relative_error=profile['relative_error'],
                                   feasible=profile['relative_error']<=target,profile=profile))
        if fn in ('inv','rsqrt'):
            for degree in NEWTON_DEGREES:
                profile,z=profiles[fit,degree]
                if profile is None:
                    candidates.extend(dict(method='newton',fit=fit,deg0=degree,iters=iteration,
                                           feasible=False,**z) for iteration in range(1,MAX_NEWTON_ITERS+1))
                    continue
                z=z.copy();history=[float(np.max(np.abs(1-z)))]
                positive=bool(np.all(z>0))
                for iteration in range(1,65):
                    with np.errstate(over='ignore',invalid='ignore'):
                        z=1-(1-z)*(1-z) if fn=='inv' else z*(1.5-.5*z*z)
                        error=float(np.max(np.abs(1-z)))
                    history.append(error)
                    if iteration<=MAX_NEWTON_ITERS:
                        candidate=dict(method='newton',fit=fit,deg0=degree,iters=iteration,
                            depth=profile['depth']+(2 if fn=='inv' else 3)*iteration,
                            relative_error=error,feasible=positive and math.isfinite(error) and error<=target,
                            profile=profile)
                        if reject_degenerate and not math.isfinite(error):
                            candidate.update(numerical_failure(FloatingPointError('nonfinite Newton error'),
                                                               domain=domain))
                        candidates.append(candidate)
                    elif iteration<=EXTENDED_MAX_NEWTON_ITERS and positive and math.isfinite(error) and error<=target:
                        extended_candidates.append(dict(method='newton',fit=fit,deg0=degree,iters=iteration,
                            depth=profile['depth']+(2 if fn=='inv' else 3)*iteration,
                            relative_error=error,feasible=True,extended_newton=True,profile=profile))
                    # Always record all 1..5 legal iterations. Beyond five,
                    # continue to collect 6..10 extended candidates and diagnose required_iters.
                    if iteration>=MAX_NEWTON_ITERS and (not math.isfinite(error) or error<=target):break
                required=next((i for i,e in enumerate(history) if math.isfinite(e) and e<=target and positive),None)
                profile['newton_model']=dict(history=history,required_iters=required,
                    required_depth=None if required is None else profile['depth']+(2 if fn=='inv' else 3)*required,
                    reason=('target reached' if required is not None else
                            'outside the convergence region' if not math.isfinite(history[-1]) or not positive
                            else 'target not reached within 64 diagnostic iterations'))
    accepted=[c for c in candidates if c['feasible']]
    extended_used=False
    if not accepted and extended_candidates:
        accepted=extended_candidates
        candidates.extend(extended_candidates)
        extended_used=True
    choice=min(accepted,key=lambda c:(c['depth'],c['relative_error'],c['method'],c.get('deg',c.get('deg0',0)),c.get('iters',0),c['fit'])) if accepted else None
    settings=({key:choice[key] for key in ('method','deg','deg0','iters','fit') if key in choice}
              if choice is not None else None)
    required=inverse_theory(domain,target) if fn=='inv' else None
    return dict(fn=fn,domain=domain,domain_ratio=domain[1]/domain[0] if domain[0]>0 else None,
                target=target,selected=settings,selected_depth=None if choice is None else choice['depth'],
                status='selected' if choice is not None else 'infeasible',required=required,
                extended_newton=extended_used,
                candidates=candidates,grid_note='endpoints, real stationary points and uniform/geometric diagnostic samples')


@lru_cache(maxsize=128)
def _stable_rsqrt(domain, target):
    """Screen low-degree Newton seeds over a 20% extension, independent of samples."""
    import numpy as np
    from ..kernels import approx
    from .approximation_failures import NUMERICAL_ERRORS
    from ..backends import CountBackend
    lo, hi = domain
    if not 0 < lo < hi or not math.isfinite(hi):
        raise ValueError("rsqrt needs a positive finite increasing domain")
    guard = (0.8 * lo, 1.2 * hi)
    # An initializer valid just on the calibration interval may leave the
    # Newton basin at the padded endpoints. Check the actual emitted arithmetic.
    grid = np.unique(np.r_[np.linspace(*guard, 8193), np.geomspace(*guard, 8193), lo, hi])
    candidates = []
    for degree in (7, 15):
        try:
            coeff = approx.remez('rsqrt', degree, guard, fit='relative')
        except NUMERICAL_ERRORS as exc:
            candidates.append(dict(method='newton', deg0=degree, feasible=False, reason=str(exc)))
            continue
        y = approx.evaluate(None, grid, 'rsqrt', 'remez', guard, coeff)
        counter = CountBackend(8)
        depth = approx.evaluate(counter, counter.input(0), 'rsqrt', 'remez', guard, coeff).depth
        z = y * np.sqrt(grid)
        stable = bool(np.all((z > 0) & (z < math.sqrt(3))))
        for iteration in range(1, EXTENDED_MAX_NEWTON_ITERS + 1):
            with np.errstate(over='ignore', invalid='ignore'):
                y = y * (1.5 - (grid * 0.5) * (y * y))
                err = np.abs(1 - np.sqrt(grid) * y)
            worst = float(err.max())
            feasible = stable and math.isfinite(worst) and worst <= target
            candidates.append(dict(method='newton', deg0=degree, iters=iteration, fit='relative',
                depth=depth + 3 * iteration, feasible=feasible,
                relative_error=worst if math.isfinite(worst) else None, stable=stable,
                witness=float(grid[np.argmax(err)])))
            if feasible or not stable:
                break
    best = min((c for c in candidates if c['feasible']),
               key=lambda c: (c['depth'], c['relative_error']), default=None)
    return dict(fn='rsqrt', domain=domain, domain_ratio=hi/lo, target=target, fit_domain=guard,
                selected=None if best is None else {k:best[k] for k in ('method','deg0','iters','fit')},
                status='infeasible' if best is None else 'selected', candidates=candidates,
                selected_depth=None if best is None else best['depth'],
                extended_newton=bool(best and best['iters'] > MAX_NEWTON_ITERS),
                guard_points=len(grid), grid_note='20% extended linear and geometric grids')


def select_approximation(fn,domain,*,target=RELATIVE_TARGET,exp_ladder=False,context=None):
    if fn == 'rsqrt':
        return _stable_rsqrt(tuple(map(float, domain)), target)
    if context is None:
        return _select_approximation(fn,tuple(map(float,domain)),target,exp_ladder)
    import copy
    report=copy.deepcopy(_select_approximation(fn,tuple(map(float,domain)),target,exp_ladder,True))
    for candidate in report['candidates']:
        if candidate.get('reason') not in ('degenerate','nonfinite'):continue
        candidate.update(context,fn=fn,domain=domain,target=target)
        if candidate['method']=='remez':candidate['degree']=candidate['deg']
        else:candidate.pop('degree',None)
    return report


def softmax_adjustments(exp_calibration,inv_calibration):
    lo,hi=(float(exp_calibration[k]) for k in ('min','max'))
    smin,smax=(float(inv_calibration[k]) for k in ('min','max'))
    if smin<=0 or smax<=smin:raise ValueError('positive nondegenerate softmax sum calibration is required')
    shift=hi;scale=smax*math.exp(-shift)
    # Translate the existing 1.5-margin domain, and retain the same margin
    # after the public scale. Neither transform changes the domain ratio.
    return dict(shift=shift,inv_scale=scale,exp_domain=(lo*1.5-shift,hi*1.5-shift),
                inv_domain=(smin/1.5/smax,1.5))


def squared_softmax_adjustments(exp_calibration,key_count):
    lo,hi=(float(exp_calibration[k]) for k in ('min','max'))
    shift=hi;a0,b0=lo*1.5-shift,hi*1.5-shift
    steps=min(max(0,math.ceil(math.log2(max(b0-a0, 1e-12)))),8)
    a,b=a0/(2**steps),b0/(2**steps)
    upper=key_count*math.exp(b)
    return dict(shift=shift,steps=steps,inv_scale=upper,exp_domain=(a,b),
                inv_domain=(math.exp(a)/upper,1.0),step_inv_domain=(1/(1.5*key_count),1.5))


def centered_softmax_adjustments(exp_centered_calibration, inv_centered_calibration, key_count, *, inv_margin=1.5):
    """Tight row-mean-centered Softmax domain using calibrated denominator bounds when available."""
    lo, hi = (float(exp_centered_calibration[k]) for k in ('min', 'max'))
    shift = hi
    span = max(hi - lo, 1e-6)
    pad = 0.25 * span
    a0, b0 = (lo - pad) - shift, (hi + pad) - shift
    steps = min(max(0, math.ceil(math.log2(max(b0 - a0, 1e-12)))), 8)
    a, b = a0 / (2 ** steps), b0 / (2 ** steps)
    analytical_upper = key_count * math.exp(b)
    analytical_lower = math.exp(a)
    if inv_centered_calibration is not None and inv_centered_calibration.get('min', 0.0) > 0:
        inv_lo = float(inv_centered_calibration['min'])
        inv_hi = float(inv_centered_calibration['max'])
        inv_scale = min(analytical_upper, max(inv_hi * inv_margin, inv_lo * inv_margin, 1e-12))
        raw_lo = max(1e-12, min(inv_lo / inv_margin, inv_scale * 0.99))
        inv_lo_norm = min(raw_lo / inv_scale, 0.99)
    else:
        inv_scale = analytical_upper
        inv_lo_norm = min(analytical_lower / inv_scale, 0.99)
    return dict(center='row_mean', shift=shift, steps=steps, inv_scale=inv_scale,
                exp_domain=(a, b), inv_domain=(inv_lo_norm, 1.0),
                step_inv_domain=(1.0 / (1.5 * key_count), 1.5))


def budget_softmax_adjustments(exp_calibration, key_count, steps, rho):
    """A1 analytical bounds; only exact calibration statistics enter here."""
    if steps not in range(9) or rho not in INV_BUDGETS or key_count < 1:
        raise ValueError('softmax budget requires k in 0..8, a registered rho and positive key count')
    lo,hi=(float(exp_calibration[key]) for key in ('min','max'))
    a,b=(lo*1.5-hi)/(2**steps),(hi*1.5-hi)/(2**steps)
    upper=key_count*math.exp(b)
    repeated=((1-rho)**2/(1.5*key_count),1.5*(1+rho)**2)
    return dict(shift=hi,steps=steps,inv_scale=upper,exp_domain=(a,b),
                inv_domain=(math.exp(a)/upper,1.0),step_inv_domain=repeated,
                final_inv_domain=repeated)


def softmax_budget_candidate(exp_calibration, key_count, steps, rho):
    """Return one feasible bounded configuration, with every fit attempt."""
    adjusted=budget_softmax_adjustments(exp_calibration,key_count,steps,rho)
    roles=[('exp','exp',RELATIVE_TARGET/(2**steps)),
           ('inv','inv',rho if steps else RELATIVE_TARGET)]
    if steps:roles.extend((('step_inv','inv',rho),('final_inv','inv',RELATIVE_TARGET)))
    attrs={key:adjusted[key] for key in ('shift','steps','inv_scale')}
    reports={}
    for role,fn,target in roles:
        domain=adjusted[role+'_domain']
        report=select_approximation(fn,domain,target=target,exp_ladder=fn=='exp',
                                    context=dict(role=role,k=steps,rho=rho))
        reports[role]=report
        if report['selected'] is not None:
            attrs[role+'_domain']=domain
            attrs.update({role+'_'+key:value for key,value in report['selected'].items()
                          if key!='fit' or value!='absolute'})
    if steps:attrs['inv_budget']=rho
    return dict(steps=steps,rho=rho if steps else None,attrs=attrs,reports=reports,
                feasible=all(report['selected'] is not None for report in reports.values()))


def _softmax_latency(attrs, input_shape, mask_shape, *, slots, placement, profile):
    import gc
    from ..cost import estimate
    from ..dsl.parser import parse
    params='x: Cipher['+', '.join(map(str,input_shape))+']'
    if mask_shape is not None:params+=', m: Mask['+', '.join(map(str,mask_shape))+']'
    lines=[f'@fhe.program(slots={slots}, refresh="compiler", placement={json.dumps(placement)})',
           f'def softmax_cost({params}):',
           ' a=pack(x,layout='+json.dumps('score' if len(input_shape)==4 else 'token')+')']
    if mask_shape is not None:lines.append(' am=pack(m,layout="flat")')
    fields=', '.join(key+'='+repr(value) for key,value in attrs.items())
    lines.extend([' y=softmax(a,mask='+('am' if mask_shape is not None else 'None')+', '+fields+')',' return y'])
    latency=estimate(parse('\n'.join(lines)+'\n'),{},profile=profile)['latency_pred_us']
    gc.collect()
    return latency


def select_softmax_budget(exp_calibration, input_shape, *, keep='all', mask_shape=None,
                          rho=0.25, slots=16384, placement='depth-dp', profile='qwen48'):
    """Compare k=0..8 with the normalized static cost model; no samples run."""
    candidates=[]
    for steps in range(9):
        candidate=softmax_budget_candidate(exp_calibration,input_shape[-1],steps,rho)
        if candidate['feasible']:
            candidate['attrs']['keep']=keep
            candidate['latency_pred_us']=_softmax_latency(candidate['attrs'],input_shape,mask_shape,
                                                         slots=slots,placement=placement,profile=profile)
        candidates.append(candidate)
    accepted=[candidate for candidate in candidates if candidate['feasible']]
    selected=min(accepted,key=lambda c:(c['latency_pred_us'],c['steps'])) if accepted else None
    return dict(selected=selected,candidates=candidates)


def _can_use_multi_token(graph, shape, slots):
    """Check the actual lane layout used by pack, including grouped sequences."""
    from ..kernels.layout import multi_token_layout, MultiScoreLayout, KernelError
    if len(shape) != 3 or shape[0] != 1 or shape[1] <= 1:
        return False
    try:
        layout = multi_token_layout(slots, *shape[1:])
        stride = layout.stride
        for v in graph.inputs:
            dims = graph.tensors[v].shape
            if len(dims) == 3 and (dims[:2] != shape[:2]
                                    or multi_token_layout(slots, *dims[1:]).stride != stride):
                return False
    except KernelError:
        return False
    for node in graph.nodes:
        a = node.attrs
        dims = graph.tensors[node.inputs[0]].shape
        if node.op == 'slice':
            if a.get('axis') != 1 or a.get('step', 1) != 1:
                return False
            start, stop, _ = slice(a.get('start'), a.get('end'), 1).indices(dims[1])
            if stop - start != 1 or (dims[-1] > stride and stride != slots):
                return False
        elif node.op == 'rmsnorm' and a.get('group_size') is not None:
            gs = int(a['group_size'])
            if gs <= 0 or gs & (gs - 1) or stride % gs:
                return False
        elif node.op in ('shuffle', 'select'):
            if dims[-1] > stride or (node.op == 'select' and max(dims[1:]) > slots // 2):
                return False
        elif node.op == 'softmax':
            # A rank-three feature softmax uses TokenLayout, not MultiScoreLayout.
            if len(dims) != 4 or a.get('keep', 'all') not in ('all', 'causal'):
                return False
            if a.get('mask') and (dims[-1] > slots // 2
                                  or graph.tensors[a['mask']].shape != (1, dims[-1])):
                return False
        elif node.op == 'matmul':
            right = graph.tensors[node.inputs[1]].shape
            heads, kv = a['heads'], a['kv_heads']
            if (len(right) != 3 or right[1] != layout.L or min(heads, kv) <= 0
                    or heads % kv or right[-1] % kv):
                return False
            dh = right[-1] // kv
            if not dh or dh & (dh - 1) or (a['transpose_b'] and dims[-1] != heads * dh):
                return False
            # The chunked attention kernel consumes exactly one full ring.
            if heads * dh > stride:
                if (layout.L * stride != slots or heads != kv or dh > stride
                        or heads % (stride // dh) or layout.L > stride):
                    return False
            elif layout.token_groups == 1 and 2 * layout.L * stride > slots:
                return False
            ring = layout.tokens_per_ct * layout.token_groups
            try:
                score = MultiScoreLayout(slots, layout.L, heads, layout.L, stride,
                                         max(dh, 1 << (ring - 1).bit_length()))
                if heads * dh <= stride and score.head_chunks != 1:
                    return False  # Regular matmul emits one score vector per group.
            except KernelError:
                return False
    return True


def plan(graph, calibration, *, slots=16384, placement='depth-dp', softmax_budget=False,
         profile='qwen48', softmax_reports=None, center_softmax=None,
         token_layout='auto', norm_margin=None, act_margin=None):
    if token_layout not in ('auto', 'token', 'multi_token'):
        raise ValueError(f'token_layout must be auto, token, or multi_token, got {token_layout!r}')
    names={};used=set(graph.inputs);issues=[]
    def name(v):
        if v not in names:
            stem=re.sub(r'_+','_','v_'+re.sub(r'[^A-Za-z0-9]','_',v)).rstrip('_')
            result=stem;i=2
            while result in used:result=stem+'_'+str(i);i+=1
            names[v]=result;used.add(result)
        return names[v]
    def w(v):return 'W['+json.dumps(v)+']'
    def point(key,role,domain=None,*,fn=None,target=RELATIVE_TARGET,exp_ladder=False,margin=1.5):
        if domain is None:
            lo,hi=(float(calibration[key][v]) for v in ('min','max'))
            if lo<=0 or hi<=lo:raise ValueError(f'{key}: positive nondegenerate calibration is required')
            if margin is None:
                # Wide variance ranges require room for upstream approximation errors.
                margin = 3.0 if hi / lo >= 64 else 1.5
            domain=(lo/margin,hi*margin)
        report=select_approximation(fn or role,domain,target=target,exp_ladder=exp_ladder)
        if report['selected'] is None:
            issues.append(dict(key=key,report=report))
            return f'{role}_domain={domain!r}'
        fields=dict(report['selected'],domain=report.get('fit_domain',domain))
        if fields.get('fit')=='absolute':fields.pop('fit')
        return ', '.join(f'{role}_{field}={json.dumps(value) if isinstance(value,str) else repr(value)}'
                         for field,value in fields.items())
    params=[]
    for v in graph.inputs:
        t=graph.tensors[v];kind='Mask' if t.kind=='mask' else 'Cipher'
        params.append(f'{v}: {kind}[{", ".join(map(str,t.shape))}]')
    lines=[f'@fhe.program(slots={slots}, refresh="compiler", placement={json.dumps(placement)})',
           f'def {graph.name}({", ".join(params)}):']
    for v in graph.inputs:
        shape=graph.tensors[v].shape
        stem = next((n for n in graph.consumers(v) if n.op == 'patchify'), None)
        target, extra = v, ''
        if stem is not None:
            if len(graph.consumers(v)) != 1:
                raise ValueError('patch packing requires a single image stem')
            target = stem.outputs[0]
            shape = graph.tensors[target].shape
            extra = f", patch={tuple(stem.attrs['patch'])!r}"
        if len(shape)==3:
            layout = ('multi_token' if token_layout != 'token' and _can_use_multi_token(graph, shape, slots)
                      else 'token')
        else:
            layout='flat'
        lines.append(f'    {name(target)} = pack({v}, layout="{layout}"{extra})')
    for node in graph.nodes:
        if node.op == 'patchify':
            continue
        a=node.attrs;out=node.outputs[0];x=name(node.inputs[0]);kind=node.op
        if kind=='linear':
            expr=f'linear({x}, w={w(a["weight"])}, algo="bsgs"'
            if a.get('bias') is not None:expr+=', b='+w(a['bias'])
            expr+=')'
        elif kind in ('layernorm','rmsnorm'):
            args=[x,'eps='+repr(float(a['eps'])),point(out+'::rsqrt','rsqrt',margin=norm_margin)]
            if kind == 'rmsnorm' and a.get('group_size') is not None:
                args.append('group_size=' + repr(int(a['group_size'])))
            for src,dst in (('weight','w'),('bias','b')):
                if a.get(src) is not None:args.append(dst+'='+w(a[src]))
            expr=kind+'('+', '.join(args)+')'
        elif kind=='softmax':
            key_count=graph.tensors[node.inputs[0]].shape[-1]
            if softmax_budget:
                selection=select_softmax_budget(calibration[out+'::exp'],graph.tensors[node.inputs[0]].shape,
                    keep=a['keep'],mask_shape=graph.tensors[a['mask']].shape if a.get('mask') else None,
                    slots=slots,placement=placement,profile=profile)
                if softmax_reports is not None:softmax_reports[out]=selection
                if selection['selected'] is None:
                    failed=next(report for candidate in selection['candidates']
                                for report in candidate['reports'].values() if report['selected'] is None)
                    raise ApproximationLimitError(out+'::softmax',failed)
                fields=selection['selected']['attrs']
                args=[x,'axis=-1','mask='+(name(a['mask']) if a.get('mask') else 'None')]
                args.extend(key+'='+repr(value) for key,value in fields.items())
                lines.append(f'    {name(out)} = softmax('+', '.join(args)+')')
                continue
            use_centered = (
                center_softmax is True
                and (out + '::exp_centered') in calibration
            )
            if not use_centered:
                adjusted = squared_softmax_adjustments(calibration[out+'::exp'], key_count)
                # Fall back to row-mean centering + calibrated denominator bounds if uncentered fails.
                if center_softmax is not False and (out + '::exp_centered') in calibration:
                    inv_probe = select_approximation('inv', adjusted['inv_domain'])
                    exp_probe = select_approximation('exp', adjusted['exp_domain'],
                                                     target=RELATIVE_TARGET/(2**adjusted['steps']), exp_ladder=True)
                    if (inv_probe['selected'] is None or inv_probe.get('extended_newton')
                            or exp_probe['selected'] is None):
                        use_centered = True
            if use_centered:
                adjusted = centered_softmax_adjustments(
                    calibration[out + '::exp_centered'],
                    calibration.get(out + '::inv_centered'),
                    key_count,
                )
            args=[x,'axis=-1','keep='+json.dumps(a['keep']),
                  'mask='+(name(a['mask']) if a.get('mask') else 'None')]
            if adjusted.get('center') is not None:
                args.append('center='+json.dumps(adjusted['center']))
            args.extend([
                  'shift='+repr(adjusted['shift']),'inv_scale='+repr(adjusted['inv_scale']),
                  'steps='+repr(adjusted['steps']),
                  point(out+'::exp','exp',adjusted['exp_domain'],
                        target=RELATIVE_TARGET/(2**adjusted['steps']),exp_ladder=True),
                  point(out+'::inv','inv',adjusted['inv_domain'])])
            if adjusted['steps']:
                args.append(point(out+'::step_inv','step_inv',adjusted['step_inv_domain'],fn='inv'))
            expr='softmax('+', '.join(args)+')'
        elif kind=='matmul':
            expr='matmul('+', '.join(name(v) for v in node.inputs)+', '+', '.join(
                key+'='+repr(a[key]) for key in ('transpose_b','heads','kv_heads','scale'))+')'
        elif kind in ('add','sub','mul'):
            rhs=name(node.inputs[1]) if len(node.inputs)==2 else w(a['const'])
            rev=', reverse=True' if a.get('reverse') else ''
            expr=f'{kind}({x}, {rhs}{rev})'
        elif kind=='act':
            lo_raw,hi_raw=(float(calibration[node.inputs[0]][v]) for v in ('min','max'))
            margin = act_margin if act_margin is not None else (2.2 if max(abs(lo_raw),abs(hi_raw)) >= 8 else 1.5)
            lo=lo_raw*margin if lo_raw<0 else (lo_raw/margin if lo_raw>0 else -0.5)
            hi=hi_raw*margin if hi_raw>0 else (hi_raw/margin if hi_raw<0 else 0.5)
            if not lo<hi:
                lo,hi=lo_raw-0.5,hi_raw+0.5
            from ..kernels.poly import SMOOTH_GATES, smooth_degrees
            bound=max(abs(lo),abs(hi))
            if a['fn'] in SMOOTH_GATES and bound >= 8:
                degrees=smooth_degrees(a['fn'],bound)
                expr=(f'act({x}, fn={json.dumps(a["fn"])}, method="composite", '
                      f'degrees={degrees!r}, domain={(-bound,bound)!r})')
            else:
                expr=f'act({x}, fn={json.dumps(a["fn"])}, method="cheb", deg=127, domain={(lo,hi)!r})'
        elif kind=='shuffle':
            expr=f'shuffle({x}, index={tuple(a["index"])!r}, sign={tuple(a["sign"])!r})'
        elif kind=='select':expr=f'select({x}, {name(node.inputs[1])})'
        elif kind=='flatten':expr=f'flatten({x}, start_dim=1)'
        elif kind=='slice':expr=f'slice({x}, axis={a["axis"]}, start={a["start"]}, end={a["end"]}, step={a["step"]})'
        else:raise ValueError(f'{node.id}: 暂不支持 {kind} in token rule planning')
        lines.append(f'    {name(out)} = {expr}')
    lines.append('    return '+', '.join(name(v) for v in graph.outputs))
    if issues:
        error=ApproximationLimitError(issues[0]['key'],issues[0]['report'])
        error.issues=issues
        raise error
    return '\n'.join(lines)+'\n'
