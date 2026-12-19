"""Bounded MLIR inspection snapshots for one compiler invocation, never a process."""

from asyncio import current_task
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from sys import getsizeof
from threading import get_ident


_MAX_BYTES = 32 << 20
_MAX_RECORD = 256 << 10
_TYPES = frozenset(('fhe.ct', 'fhe.pt', 'rns.poly', 'rns.ct', 'rns.pt', 'rns.evk', 'vm.ref'))
_ATTRS = frozenset(('rns.basis', 'fhe.crypto_context', 'flow.device_affinity'))
_current = ContextVar('hefra_inspect_scope', default=None)


def _task():
    try:
        return current_task()
    except RuntimeError:  # No running event loop.
        return None


def _size(value, depth=0):
    """Bound copied containers and reject opaque MLIR leaves (including resources)."""
    if type(value) in (str, int, bool, float, type(None)):
        return getsizeof(value)
    if type(value) not in (dict, list) or depth >= 16 or len(value) > 4096:
        return _MAX_RECORD + 1
    size = getsizeof(value)
    if type(value) is dict:
        size += sum(map(getsizeof, value))
        value = value.values()
    for child in value:
        size += _size(child, depth + 1)
        if size > _MAX_RECORD:
            break
    return size


class _Scope:
    def __init__(self, ctx, max_types, max_attrs):
        self.thread, self.task = get_ident(), _task()
        self.ctx = ctx
        self.types, self.attrs = {}, {}
        self.max_types, self.max_attrs = max_types, max_attrs
        self.remaining = _MAX_BYTES
        # Ordinary Stage 1 template PTs share this lifetime, not their payloads.
        self.pt_refs = {}

    def clear(self):
        # A copied Context can outlive its creator. Invalidate it as well.
        self.thread = self.task = self.ctx = None
        self.types.clear()
        self.attrs.clear()
        self.pt_refs.clear()


def active_scope():
    scope = _current.get()
    # ContextVar propagation copies the *binding*, not the mutable tables.
    if scope is not None and scope.thread == get_ident() and scope.task is _task():
        return scope


@contextmanager
def inspect_scope(ctx=None, *, max_types=4096, max_attrs=8192):
    """Cache only in this thread/task, optionally restricted to a single Context."""
    if any(type(n) is not int or n < 0 for n in (max_types, max_attrs)):
        raise ValueError('inspection limits must be nonnegative integers')
    scope = _Scope(ctx, max_types, max_attrs)
    token = _current.set(scope)
    try:
        yield
    finally:
        scope.clear()
        _current.reset(token)


def inspect(handle, raw, wrapper, *, is_type, readonly):
    scope = active_scope()
    # Hefra's registered types/attrs have the base MLIR wrappers. Pass other
    # casters and invalid arguments straight through to the native binding.
    if scope is None or type(handle) is not wrapper:
        return raw(handle)
    table, limit = (scope.types, scope.max_types) if is_type else (scope.attrs, scope.max_attrs)
    if not limit:
        return raw(handle)
    ctx = handle.context
    if scope.ctx is not None and ctx is not scope.ctx:
        return raw(handle)
    # Both wrappers are strong references. Different Python wrappers for the
    # same uniqued MLIR handle compare and hash equally in a live Context.
    key = (ctx, handle)
    try:
        record = table.get(key)
    except TypeError:  # e.g. an unhashable Context subclass
        return raw(handle)
    if record is None:
        record = raw(handle)
        if (type(record) is not dict or len(table) >= limit or
                record.get('kind') not in (_TYPES if is_type else _ATTRS)):
            return record
        size = _size(record) + getsizeof(key) + getsizeof(handle) + 128  # table overhead
        if size > min(scope.remaining, _MAX_RECORD):
            return record
        scope.remaining -= size
        table[key] = record
    return record if readonly else deepcopy(record)
