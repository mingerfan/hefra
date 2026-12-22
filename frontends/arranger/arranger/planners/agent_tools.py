"""Held-out structural, arithmetic and cost feedback for the LLM planner."""

from dataclasses import dataclass, replace
import ast
import re

import numpy as np

from ..analyzer import reference_forward, approximation_points, approximation_values
from ..backends import BackendError, MockBackend
from ..backends.mock import validation_backend
from ..cost import PROFILES, estimate, estimate_normalized, estimate_fast, estimate_normalized_fast
from ..data.cifar import heldout_set, MEAN, STD
from ..dsl.errors import PTDSLError
from ..dsl.parser import parse
from ..dsl.printer import print_program
from ..dsl.typecheck import check
from ..fast_pipeline import FastBatchedMockBackend, classification_screen_failed, validation_batches
from ..intake import Graph
from ..metrics import compare, passes
from ..models.info import ModelInfo
from ..kernels.layout import MuxLayout, unpack_flat, unpack_mux
from ..kernels.cnn import DifferenceLayout
from ..kernels.layout import MultiMuxLayout, MultiFlatLayout, unpack_multi
from ..lower import LoweringError, decode_outputs, lower, pack_inputs
from ..placement import PlacementError
from ..tensor_sim import (cached_estimate, identity_token, result_cache_get,
                          result_cache_put, run_tensor, timed, timing_snapshot, reset_timing)


FEASIBLE_MAX_U = 0.90
VAL_BATCH = 20
MOCK_VAL_BATCH = 10
MAX_ACC_DROP_PP = 0.5


@dataclass
class AgentContext:
    graph: Graph
    weights: dict
    calibration: dict
    weight_shapes: dict
    val_images: np.ndarray
    val_exact_logits: np.ndarray
    val_labels: np.ndarray
    val_exact_top1: float
    probe_images: np.ndarray
    probe_act_inputs: list
    needed_margin: dict
    act_tensors: list
    model_name: str
    profile: str = "qwen48"
    val_split: str = "test[9000:10000]"
    normalization: tuple = (MEAN, STD)
    model_info: object = None
    samples: object = None
    val_inputs: object = None
    prompt_version: str = "r8-v4"
    placement: str | None = None
    tune_search: str = "sweep"
    crypto_catalog: bool = False
    allow_research_crypto: bool = False
    slots: int | None = None
    crypto_profile: str | None = None


def apply_placement(source, ctx) -> str:
    if getattr(ctx, 'placement', None) is None:
        return source
    lines = source.splitlines(keepends=True)
    headers = [i for i, line in enumerate(lines) if re.match(r'^\s*@fhe\.program\(', line)]
    if len(headers) != 1:
        return source
    index = headers[0]
    line = lines[index]
    try:
        call = ast.parse(line.strip()[1:], mode='eval').body
        if not isinstance(call, ast.Call) or call.args or any(k.arg is None for k in call.keywords):
            return source
        if len({k.arg for k in call.keywords}) != len(call.keywords):
            return source
        values = dict(refresh='agent', placement=ctx.placement, l_max=5, boot_out_level=5)
        for keyword in call.keywords:
            if keyword.arg in values:
                keyword.value = ast.Constant(values.pop(keyword.arg))
        call.keywords.extend(ast.keyword(arg=name, value=ast.Constant(value)) for name, value in values.items())
        ending = '\r\n' if line.endswith('\r\n') else '\n' if line.endswith('\n') else ''
        lines[index] = line[:len(line)-len(line.lstrip())]+'@'+ast.unparse(call)+ending
    except (SyntaxError, ValueError, TypeError):
        return source
    return ''.join(lines)


def cost_feedback(program, ctx, estimator, line_text):
    active_profile = ctx.profile
    crypto_spec = None
    if program.header.crypto_profile is not None:
        from ..crypto_params import get_crypto_profile, estimate_crypto_adjusted_cost
        crypto_spec = get_crypto_profile(program.header.crypto_profile)
        active_profile = crypto_spec.cost_profile
    if crypto_spec is not None and not crypto_spec.supports_boot:
        cost = estimate(program, ctx.weights, profile=active_profile, placement_model="lazy", verify_plan=False)
    else:
        cost = cached_estimate(program, ctx.weights, active_profile, estimator, cache=False)
    if crypto_spec is not None:
        adjusted = estimate_crypto_adjusted_cost(cost, crypto_spec)
        cost = dict(cost)
        if adjusted["feasible_for_depth"]:
            cost["latency_pred_us"] = adjusted["latency_pred_us"]
            cost["boots_pred"] = adjusted["boots_pred"]
        cost["crypto_eval"] = adjusted
    feedback = {key: cost[key] for key in ('latency_pred_us', 'boots_pred', 'max_depth', 'ops_total', 'rot_keys',
                                         'placement_model', 'placement_exact', 'barriers', 'boot_share')}
    if crypto_spec is not None:
        feedback['crypto_profile'] = crypto_spec.name
        feedback['crypto_eval'] = cost['crypto_eval']
    feedback['hotspots'] = [dict(row, line_text=line_text(row['line']),
                               call_texts=[line_text(line) for line in row['call_lines']])
                            for row in cost['hotspots']]
    if getattr(ctx, 'prompt_version', None) == 'r8-v11':
        feedback['placement_variant'] = cost.get('refresh_plan', {}).get('variant')
        remaining = {(row['line'], tuple(row['call_lines'])): row['mean']
                     for row in cost.get('refresh_plan', {}).get('levels_left_at_refresh', [])}
        for row in feedback['hotspots']:
            row['levels_left_at_refresh'] = remaining.get((row['line'], tuple(row['call_lines'])))
    return cost, feedback


def build_context(graph, calibration, n_val=1000, *, samples=None, normalization=(MEAN, STD)) -> AgentContext:
    if isinstance(graph,ModelInfo) and getattr(graph.graph,'intake_stats',{}).get('transformer_normalized'):
        from ..transformer_validation import context
        return context(graph,calibration,samples=samples,n_val=n_val,normalization=normalization)
    info = graph if isinstance(graph, ModelInfo) else None
    if info is not None:
        graph = info.graph
        if samples is None:
            raise ValueError('ModelInfo requires its original sample splits')
        inputs, labels = samples.get('heldout', n_val)
        images = inputs[graph.inputs[0]]
    else:
        # Compatibility with historical callers and their frozen reader tests.
        images, labels = heldout_set(n_val, normalization=normalization)
        images = images.reshape((len(images), *graph.tensors[graph.inputs[0]].shape[1:]))
        inputs = {graph.inputs[0]: images}
    act_tensors = [name for node, name in approximation_points(graph)]
    needed = dict.fromkeys(act_tensors, 0.0)
    logits, probes = [], []
    for start in range(0, len(images), VAL_BATCH):
        batch = images[start:start+VAL_BATCH]
        values = reference_forward(graph, {name: value[start:start+VAL_BATCH] for name, value in inputs.items()}, keep=True)
        logits.append(values[graph.outputs[0]].copy())
        point_values = approximation_values(graph, values)
        if start == 0:
            probe_values = approximation_values(graph, {name: value[:4] for name, value in values.items()})
            probes = [probe_values[name].copy() for name in act_tensors]
        for name in act_tensors:
            value = point_values[name]
            value = value.reshape(len(batch), -1) if value.ndim > 1 else value.reshape(1, -1)
            limits = calibration[name]
            margin = np.maximum(value.max(axis=1)/limits["max"], value.min(axis=1)/limits["min"])
            needed[name] = max(needed[name], float(margin.max()))
        del values
    exact_logits = np.concatenate(logits)
    return AgentContext(graph=graph, weights=graph.weights, calibration=calibration,
                        weight_shapes={name: value.shape for name, value in graph.weights.items()},
                        val_images=images, val_exact_logits=exact_logits, val_labels=labels,
                        val_exact_top1=(float(100*np.mean(exact_logits.argmax(axis=1) == labels))
                                        if labels is not None and (info is None or info.task == 'classification') else None),
                        probe_images=images[:4], probe_act_inputs=probes, needed_margin=needed,
                        act_tensors=act_tensors, model_name=graph.name, normalization=normalization,
                        model_info=info, samples=samples, val_inputs=inputs,
                        val_split=('test[9000:10000]' if info is None or info.split.get('kind') == 'legacy_cifar'
                                   else 'heldout'))


def _unpack(value, layout):
    if isinstance(layout, DifferenceLayout):
        return value.value
    if isinstance(layout, (MultiMuxLayout, MultiFlatLayout)):
        return unpack_multi([item.value for item in value], layout)
    if isinstance(layout, MuxLayout):
        return np.stack([unpack_mux(sample, layout) for sample in value.value])
    return unpack_flat(value.value, layout).copy()


def _approximation_ops(program):
    from ..kernels.transformer import approximation
    return [replace(op, attrs=approximation(op.attrs, "rsqrt", "rsqrt"))
            if op.kind in ("layernorm", "rmsnorm") else op
            for op in program.ops if op.kind in ("act", "maxpool", "layernorm", "rmsnorm")]


def _exact_check(program, ctx, *, engine="mock", fast_mock: bool = True):
    from ..transformer_lower import uses_transformer
    if uses_transformer(program, include_flat_norm=False):
        from ..transformer_validation import exact_check
        return exact_check(program,ctx,engine=engine,fast_mock=fast_mock)
    ops = _approximation_ops(program)
    collected = []

    def exact_observer(name, value, layout, cfg):
        collected.append(_unpack(value, layout))

    count = len(ctx.probe_images)
    probe_inputs = getattr(ctx, 'val_inputs', None)
    if engine == "tensor":
        def tensor_exact_observer(name, data, cfg):
            collected.append(np.array(data, copy=True))
        inputs = ({k: v[:count] for k, v in probe_inputs.items()}
                  if len(program.params) > 1 and probe_inputs is not None else ctx.probe_images)
        logits = [run_tensor(program, ctx.weights, inputs,
            observer=tensor_exact_observer, act_mode="exact", cache=False)]
    else:
        backend = validation_backend(FastBatchedMockBackend if fast_mock else MockBackend)(
            program.header.slots, batch=count)
        try:
            backend.bind(pack_inputs(program, [probe_inputs[name][:count] for name in ctx.graph.inputs]
                                     if probe_inputs is not None else [ctx.probe_images]))
            values, layouts = lower(program, ctx.weights, backend, act_mode="exact", observer=exact_observer)
            logits = decode_outputs([value.value for value in values], layouts)
        finally:
            backend.release_batch()
    reference = ctx.val_exact_logits[:count]
    logit_diff = (float(np.max(np.abs(logits[0]-reference)))
                  if len(logits) == 1 and logits[0].shape == reference.shape else None)
    first = None
    for index, (actual, expected) in enumerate(zip(collected, ctx.probe_act_inputs)):
        difference = float(np.max(np.abs(actual-expected))) if actual.shape == expected.shape else None
        if difference is None or not np.allclose(actual, expected, atol=1e-12, rtol=1e-12):
            first = dict(act_index=index, graph_tensor=ctx.act_tensors[index],
                         program_line=ops[index].lineno, max_diff=difference)
            break
    if first is None and len(collected) != len(ctx.act_tensors):
        index = min(len(collected), len(ctx.act_tensors))
        first = dict(act_index=index, graph_tensor=ctx.act_tensors[index] if index < len(ctx.act_tensors) else None,
                     program_line=ops[index].lineno if index < len(ops) else None, max_diff=None)
    matched = logit_diff is not None and np.allclose(logits[0], reference, atol=1e-12, rtol=1e-12)
    return dict(ok=first is None and matched, logit_max_diff=logit_diff, first_mismatch=first,
                act_count=[len(collected), len(ctx.act_tensors)])


@timed('validation_s')
def validate(program, ctx, n: int | None = None, *, boot_nodes=None,
             stop_on_divergence=True, engine: str = "mock", cache: bool = True,
             output_callback=None, fast_mock: bool = True, two_stage_screen: bool = False,
             screen_k: int = 8) -> dict:
    """Apply validation checks to the first n held-out images (all by default)."""
    if getattr(ctx, 'prompt_version', 'r8-v4') in ('r8-v8','r8-v9','r8-v10','r8-v11'):
        from ..dsl.interface import require_interface
        require_interface(program, ctx.model_info)
    from ..transformer_lower import uses_transformer
    token = uses_transformer(program, include_flat_norm=False)
    images = ctx.val_images if n is None else ctx.val_images[:n]
    profile = PROFILES[getattr(ctx, "profile", "qwen48")]
    if engine not in ("mock", "tensor"):
        raise ValueError("engine must be mock or tensor")
    monitor = profile['boot_input_bound'] is not None or profile['boot_abs_error'] is not None
    if engine == "tensor" and monitor:
        raise ValueError("bootstrap input bounds and noise require engine='mock'")
    if engine == "mock" and boot_nodes is None and (not token or monitor):
        estimator = estimate_normalized if getattr(ctx,'prompt_version','r8-v4') in ('r8-v7','r8-v8','r8-v9','r8-v10','r8-v11') else estimate
        if getattr(ctx, 'placement', None):
            estimator = estimate_normalized_fast if estimator is estimate_normalized else estimate_fast
        boot_nodes = cached_estimate(program, ctx.weights, ctx.profile, estimator, cache=cache)['boot_nodes']
    noise = (profile['boot_abs_error'], 20261022) if profile['boot_abs_error'] else None
    if token:
        from ..transformer_validation import validate as token_validate
        return token_validate(program, ctx, n, engine=engine, stop_on_divergence=stop_on_divergence,
                              output_callback=output_callback, fast_mock=fast_mock,
                              two_stage_screen=two_stage_screen, screen_k=screen_k,
                              boot_nodes=boot_nodes, noise=noise, boot_input_bound=profile['boot_input_bound'])
    ops = _approximation_ops(program)
    screen = screen_k if two_stage_screen and stop_on_divergence else None
    image_id = None
    result_key = None
    if engine == "tensor" and cache and output_callback is None:
        # References distinguish live datasets and weights without reading or hashing their bytes.
        image_id = (identity_token(ctx.val_images), identity_token(ctx.weights))
        result_identity = (image_id, identity_token(ctx.val_exact_logits), identity_token(ctx.val_labels),
                           ctx.profile, tuple(ctx.act_tensors), tuple(op.lineno for op in ops))
        if getattr(ctx, 'prompt_version', None) in ('r8-v10','r8-v11'):
            result_identity += ('r8-v10',)
        result_key = (print_program(program), result_identity, len(images), stop_on_divergence, engine, screen)
        hit, saved = result_cache_get(result_key)
        if hit:
            return saved
    rows = [dict(program_line=op.lineno, graph_tensor=ctx.act_tensors[index], max_u=0.0,
                 obs_min=None, obs_max=None,
                 deg=op.attrs["deg"], method=op.attrs["method"], degrees=op.attrs.get("degrees"),
                 domain=op.attrs["domain"]) for index, op in enumerate(ops)]
    for row,op in zip(rows,ops):
        if op.attrs['method']=='composite':
            row['eps']=op.attrs['eps']
        elif op.attrs['method']=='newton':
            row.update(deg0=op.attrs['deg0'],iters=op.attrs['iters'])
    labels = None if ctx.val_labels is None else ctx.val_labels[:len(images)]
    info = getattr(ctx, 'model_info', None)
    labelled_classification = labels is not None and (info is None or info.task == 'classification')
    validation = dict(agree=0, total=len(images), diverged=False, n_diverged=0, diverged_indices=[],
                      images_done=0, worst_acts=[], max_u=0.0,
                      boot_input_max_abs=None if engine == "tensor" else 0.0,
                      boot_input_bound=profile['boot_input_bound'],
                      **(dict(top1=0.0, exact_top1=float(100*np.mean(ctx.val_exact_logits[:len(images)].argmax(axis=1)
                                                          == labels))) if labelled_classification else {}))
    outputs = np.full_like(ctx.val_exact_logits[:len(images)], np.nan)
    threshold = info.threshold if info is not None else {'acc_drop_pp': MAX_ACC_DROP_PP}
    reference = ctx.val_exact_logits[:len(images)]
    watch = set(boot_nodes or ())
    batch_size = min(VAL_BATCH, MOCK_VAL_BATCH) if engine == "mock" else VAL_BATCH

    def run_batch(indices):
        take = indices if screen is not None else slice(int(indices[0]), int(indices[-1])+1)
        batch = images[take]
        # Keep failed vector-batch observations separate from the per-image retries.
        observations = [dict(obs_min=None, obs_max=None, max_u=0.0) for _ in rows]
        observed = 0

        def observer(name, value, layout, cfg):
            if isinstance(layout, (MultiMuxLayout, MultiFlatLayout, DifferenceLayout)):
                data = _unpack(value, layout)
            else:
                data = value.value[..., layout.index_grid()] if isinstance(layout, MuxLayout) else value.value[..., :layout.size]
            tensor_observer(name, data, cfg)

        def tensor_observer(name, data, cfg):
            nonlocal observed
            row = observations[observed]
            observed += 1
            row["obs_min"] = float(data.min())
            row["obs_max"] = float(data.max())
            if cfg == ("exact",):
                return
            lo, hi = cfg[2:4]
            from ..domain_criteria import maximum_u
            row["max_u"] = maximum_u(data, (lo,hi), fn=ops[observed-1].attrs.get('fn'),
                version=getattr(ctx,'prompt_version','r8-v4'))
            if ops[observed-1].kind == 'maxpool' and row['max_u'] > 1:
                raise BackendError('maxpool comparison input leaves its domain')

        def restore(records):
            for name, minimum, maximum, cfg in records:
                tensor_observer(name, np.asarray([minimum, maximum], dtype=np.float64), cfg)

        tensor_observer.restore = restore
        backend = None
        if engine == "mock":
            backend = validation_backend(FastBatchedMockBackend if fast_mock else MockBackend)(
                program.header.slots, batch=len(batch), watch=watch, noise=noise)
            if screen is not None and noise is not None:
                backend.noise_rows = indices % batch_size
        logits, error = None, None
        inputs = getattr(ctx, 'val_inputs', None)
        try:
            if engine == "tensor":
                if len(program.params) > 1 and inputs is not None:
                    batch = {k: v[take] for k, v in inputs.items()}
                batch_start = tuple(map(int, indices)) if screen is not None else int(indices[0])
                logits = run_tensor(program, ctx.weights, batch, observer=tensor_observer,
                                    cache=cache, image_id=image_id, batch_start=batch_start)
            else:
                backend.bind(pack_inputs(program,
                    [inputs[name][take] for name in ctx.graph.inputs]
                    if inputs is not None else [batch]))
                values, layouts = lower(program, ctx.weights, backend, observer=observer)
                logits = decode_outputs([value.value for value in values], layouts)[0]
            if not np.isfinite(logits).all():
                raise BackendError("Mock arithmetic produced a nonfinite value")
        except BackendError as exc:
            logits, error = None, str(exc)
        finally:
            if backend is not None:
                backend.release_batch()
        boot_max = max(backend.watch_max.values(), default=0.0) if backend is not None else None
        return logits, observations, boot_max, error

    def record(logits, observations, boot_max, indices):
        for row, observation in zip(rows, observations):
            if observation["obs_min"] is not None:
                row["obs_min"] = (observation["obs_min"] if row["obs_min"] is None
                                  else min(row["obs_min"], observation["obs_min"]))
                row["obs_max"] = (observation["obs_max"] if row["obs_max"] is None
                                  else max(row["obs_max"], observation["obs_max"]))
                row["max_u"] = max(row["max_u"], observation["max_u"])
        if engine == "mock":
            validation["boot_input_max_abs"] = max(validation["boot_input_max_abs"], boot_max)
        if logits is not None:
            outputs[indices] = logits
        validation["images_done"] += len(indices)

    for first, indices in validation_batches(images, batch_size, screen_k=screen):
        logits, observations, boot_max, error = run_batch(indices)
        if first or error is None:
            record(logits, observations, boot_max, indices)
            if first:
                reason = None
                if error is not None:
                    validation["error"] = error
                    validation["diverged_indices"] = indices.tolist()
                    reason = "diverged"
                elif any(row["max_u"] > 1 for row in rows):
                    reason = "max_u"
                elif profile["boot_input_bound"] is not None and boot_max > profile["boot_input_bound"]:
                    reason = "boot_input_bound"
                elif (labelled_classification or info is not None and info.task == "classification") and (
                        classification_screen_failed(reference, outputs, labels, indices, threshold)):
                    reason = "classification"
                if reason is not None:
                    validation["screen_rejected"] = reason
                    break
            continue
        for index in indices.tolist():
            single = np.array([index])
            logits, observations, boot_max, error = run_batch(single)
            record(logits, observations, boot_max, single)
            if error is not None:
                validation["diverged_indices"].append(index)
                validation["error"] = error
                if stop_on_divergence:
                    break
        if validation["diverged_indices"] and stop_on_divergence:
            break
    validation["n_diverged"] = len(validation["diverged_indices"])
    validation["diverged"] = validation["n_diverged"] > 0
    # Put the earliest domain violations before their downstream amplification.
    ordered = sorted(enumerate(rows), key=lambda item: (item[1]["max_u"] <= FEASIBLE_MAX_U,
                     item[0] if item[1]["max_u"] > FEASIBLE_MAX_U else -item[1]["max_u"]))
    validation["worst_acts"] = [row for _, row in ordered[:5]]
    validation["max_u"] = max((row["max_u"] for row in rows), default=0.0)
    validation["rows"] = rows
    incomplete = validation["images_done"] < len(images) or validation["diverged"] and stop_on_divergence
    if output_callback is not None:
        output_callback(outputs.copy())
    metric_input = (dict(values=reference, task=info.task) if info is not None else reference)
    if info is not None and info.task == 'causal_lm':
        metric_input['lengths'] = getattr(ctx, 'val_inputs')['attention_mask'][:len(images)].sum(axis=1).astype(int)
    measured = compare(metric_input, outputs, labels)
    validation.update(measured)
    if incomplete and labelled_classification:
        validation.update(top1=None, acc_drop_pp=None)
    validation["feasible"] = (not incomplete and not validation["diverged"] and validation["max_u"] <= FEASIBLE_MAX_U
                              and passes(validation, threshold)
                              and (validation['boot_input_bound'] is None
                                   or validation['boot_input_max_abs'] <= validation['boot_input_bound']))
    if getattr(ctx, 'prompt_version', 'r8-v4') in ('r8-v8','r8-v9','r8-v10','r8-v11'):
        from ..domain_criteria import summarize
        for row in rows:
            row.update(domain_source='calibrated', analytic_domain=None, u_limit=FEASIBLE_MAX_U)
        validation.update(summarize(rows))
    if result_key is not None:
        result_cache_put(result_key, validation)
    return validation


def evaluate(source: str, ctx: AgentContext, *, engine: str = "mock", cache: bool = True,
             engine_profile: str = "mock", two_stage_screen: bool = False) -> dict:
    if engine_profile == "tensor":
        engine = "tensor"
    fb = dict(stage="parse", feasible=False, exact=None, cost=None, validation=None)
    lines = source.splitlines()

    def line_text(lineno):
        return lines[lineno-1].strip() if lineno and 1 <= lineno <= len(lines) else ""

    def error_record(code, lineno, call_lines, message):
        return dict(code=code, line=lineno, line_text=line_text(lineno), call_lines=list(call_lines),
                    call_texts=[line_text(line) for line in call_lines], message=message)

    def lower_failure(exc):
        op = program.ops[exc.op_id] if exc.op_id is not None else None
        error = error_record("E_LOWER", op.lineno if op else exc.lineno,
                             op.call_lines if op else (), exc.msg)
        return dict(fb, stage="lower", error=str(exc), errors=[error])

    try:
        program = parse(source)
    except PTDSLError as exc:
        return dict(fb, error=str(exc))
    version = getattr(ctx, 'prompt_version', 'r8-v4')
    if version in ('r8-v8','r8-v9','r8-v10','r8-v11'):
        from ..dsl.interface import check_interface
        interface = check_interface(program, ctx.model_info)
        if not interface['ok']:
            return dict(fb, stage='interface', interface=interface, errors=interface['errors'])
    fb["stage"] = "typecheck"
    weight_usage = engine_profile == "tensor" or getattr(ctx, "prompt_version", "r8-v4") in ("r8-v5","r8-v6")
    checked = check(program, ctx.weight_shapes, **(dict(graph=ctx.graph) if weight_usage else {}),
                    **(dict(prompt_version=version) if version in ('r8-v8','r8-v9','r8-v10','r8-v11') else {}),
                    allow_research_crypto=getattr(ctx, 'allow_research_crypto', False))
    if not checked.ok:
        errors = [diag for diag in checked.diags if diag.severity == "error"]
        shown = errors[:20]
        if weight_usage:
            shown += [diag for diag in errors[20:] if diag.code == "E_WEIGHT_UNUSED"]
        return dict(fb, errors=[error_record(diag.code, diag.lineno, diag.call_lines, diag.msg)
                               for diag in shown])
    if version in ('r8-v9','r8-v10','r8-v11'):
        from ..margin import check_margin
        margin = check_margin(program, ctx)
        if not margin['ok']:
            return dict(fb, stage='margin', margin=margin, errors=margin['errors'])
    if version in ('r8-v7','r8-v8','r8-v9','r8-v10','r8-v11'):
        from .approximation_failures import program_failures
        numerical=program_failures(program)
        if numerical:
            return dict(fb,stage='approximation',errors=[dict(item,code='E_APPROX_NUMERICAL',
                        line_text=line_text(item['line']),call_texts=[line_text(v) for v in item['call_lines']])
                        for item in numerical])
    fb["stage"] = "exact"
    try:
        fb["exact"] = _exact_check(program, ctx, **(dict(engine="tensor") if engine_profile == "tensor" else {}))
    except LoweringError as exc:
        return lower_failure(exc)
    except BackendError as exc:
        return dict(fb, error=str(exc))
    if not fb["exact"]["ok"]:
        return fb
    fb["stage"] = "cost"
    try:
        estimator = estimate_normalized if version in ('r8-v7','r8-v8','r8-v9','r8-v10','r8-v11') else estimate
        if getattr(ctx, 'placement', None):
            estimator = estimate_normalized_fast if estimator is estimate_normalized else estimate_fast
        cost, fb['cost'] = cost_feedback(program, ctx, estimator, line_text)
    except LoweringError as exc:
        return lower_failure(exc)
    except (BackendError, PlacementError) as exc:
        return dict(fb, error=str(exc))
    fb['stage'] = 'resources'
    profile = PROFILES[ctx.profile]
    errors = [dict(code='E_RESOURCE', limit=name, value=cost[name], max=limit)
              for name, limit in profile['limits'].items() if limit is not None and cost[name] > limit]
    if program.header.crypto_profile is not None and not cost.get('crypto_eval', {}).get('feasible_for_depth', True):
        errors.append(dict(code='E_CRYPTO_DEPTH', limit='usable_levels',
                           value=cost['max_depth'], max=cost['crypto_eval'].get('reason')))
    if errors:
        return dict(fb, errors=errors)
    fb["stage"] = "validation"
    validation = validate(program, ctx, boot_nodes=cost['boot_nodes'], engine=engine, cache=cache,
                          two_stage_screen=two_stage_screen)
    fb["validation"] = {key: value for key, value in validation.items() if key not in ("rows", "feasible", "error")}
    fb["feasible"] = fb["exact"]["ok"] and validation["feasible"]
    if version in ('r8-v8','r8-v9','r8-v10','r8-v11') and validation.get('analytic_domain_violation'):
        fb['stop'] = 'analytic_domain_violation'
    if "error" in validation:
        fb["error"] = validation["error"]
    if not validation["diverged"]:
        fb["stage"] = "complete"
    return fb
