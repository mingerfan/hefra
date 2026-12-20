"""Ordered, bounded private PT packing and independent Stage 1 verification."""
from hashlib import sha256
import os
import resource
import tempfile
from threading import Barrier, Event
from types import SimpleNamespace

import pytest

from hefra._native.compile_limits import CompileLimits
from hefra.cache import CacheError, ContentStore, PackWriter, canonical_json

native = pytest.mark.skipif(os.environ.get('HEFRA_TEST_NATIVE') != '1', reason='requires native MLIR')


def _rows(items):
    return [(sha256(data).hexdigest(), len(data)) for data in items]


def _spool(writer, items, limits, *, payload=None):
    with tempfile.TemporaryFile(dir=writer.directory.parent) as f:
        f.write(b''.join(items) if payload is None else payload)
        f.flush()
        pos = f.tell()
        writer._put_spool(f.fileno(), _rows(items), limits)
        assert f.tell() == pos


def _files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('limits', [CompileLimits(8, 2), CompileLimits(1, 8 << 20), CompileLimits(3, 8 << 20)])
def test_spool_matches_serial_layout_across_batches(tmp_path, limits):
    # Start from a buffered ordinary put; fill, roll, skip repeated ranges,
    # carry a tail into the second batch and append a late planner literal.
    first = [b'bcd', b'ef', b'ef', b'12345678', b'ignored-before', b'x', b'yy']
    second = [b'a', b'yy', b'789', b'123456', b'', b'bcd', b'mn']
    with PackWriter(tmp_path/'serial', shard_bytes=6) as serial:
        for data in [b'a', *first, *second, b'last']:
            serial.put_bytes(data, verified_sha256=sha256(data).hexdigest())
    with PackWriter(tmp_path/'pt', shard_bytes=6) as pack:
        pack.put_bytes(b'a')
        _spool(pack, first, limits)
        _spool(pack, second, limits)
        _spool(pack, second, limits)  # all duplicates
        assert not (pack.directory/'pack-index.json').exists()
        pack.put_bytes(b'last')
        dest = tmp_path/'linked'
        dest.mkdir()
        assert not pack.link_into(dest)  # no implicit permission to skip QP verification
    assert _files(serial.directory) == _files(pack.directory) == _files(dest)
    assert all(not p.stat().st_mode & 0o222 for p in dest.iterdir())
    ContentStore(dest).verify_all_shards(workers=2)


def test_transfer_budget(monkeypatch):
    limits = CompileLimits(40, 64 << 20, io_depth=1)
    monkeypatch.setattr(resource, 'getrlimit', lambda what: (16, 16))
    assert limits.stream_budget(50) == (1 << 20, 4)
    assert limits.stream_budget(50, (63 << 20) + 5) == ((1 << 20) - 5, 1)
    with pytest.raises(MemoryError):
        limits.stream_budget(50, limits.memory_bytes)


@pytest.mark.parametrize('fault', ['flip', 'truncate', 'publish', 'short-write', 'stamp'])
def test_spool_failure_never_seals_index(tmp_path, monkeypatch, fault):
    import hefra.cache as cache
    data = [b'aaa', b'bbb', b'ccc', b'ddd']
    writer = PackWriter(tmp_path/'pt', shard_bytes=3)
    payload = b''.join(data)
    if fault == 'flip':
        payload = payload[:-1] + b'?'
    if fault == 'truncate':
        payload = payload[:-1]
    if fault == 'publish':
        publish = writer._publish

        def fail(f, name):
            if name == 'shard-003.pack':
                raise OSError('out of space')
            publish(f, name)

        monkeypatch.setattr(writer, '_publish', fail)
    if fault == 'stamp':
        stamp = writer._stamp

        def fail_stamp(name):
            if name == 'shard-003.pack':
                raise OSError('stamp failed')
            return stamp(name)

        monkeypatch.setattr(writer, '_stamp', fail_stamp)
    if fault == 'short-write':
        copy = cache._copy_spool_shard

        def short(fd, f, whole, spans, *args):
            if spans[0][1] == 9:
                f.write = lambda data: 1
            return copy(fd, f, whole, spans, *args)

        monkeypatch.setattr(cache, '_copy_spool_shard', short)
    with pytest.raises((CacheError, OSError), match='digest|length|space|short|stamp'), writer:
        _spool(writer, data, CompileLimits(2, 4 << 20), payload=payload)
    assert not writer.entries and not list(writer.directory.glob('*'))
    if fault != 'truncate':
        with pytest.raises(CacheError, match='aborted'):
            writer.link_into(tmp_path)


def test_spool_failure_ordinal_and_worker_cleanup(tmp_path, monkeypatch):
    import hefra.cache as cache
    barrier, done = Barrier(2, timeout=5), Event()

    def fail(fd, f, whole, spans, *args):
        barrier.wait()
        if spans[0][1]:
            done.set()
            raise OSError('later')
        assert done.wait(5)
        raise OSError('earlier')

    monkeypatch.setattr(cache, '_copy_spool_shard', fail)
    writer = PackWriter(tmp_path/'pt', shard_bytes=3)
    with pytest.raises(OSError, match='earlier'), writer:
        _spool(writer, [b'aaa', b'bbb'], CompileLimits(2, 4 << 20))
    assert done.is_set() and not list(writer.directory.iterdir())


@native
def test_ordered_root_before_spool_and_no_partial_recipe_hits(tmp_path, monkeypatch):
    from hefra._native import offline
    from hefra.mlir import inspect_scope
    from hefra.stage1 import Stage1Error, _native_offline as stage
    from hefra.stage1.nonlinear import digest
    from test_cpp_s2_offline import _scalar
    ctx = SimpleNamespace(context_id='test')
    tasks = [_scalar(i) for i in (1, 2, 3, 1)]
    expected = offline.run_batch(tasks, backend='python')
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    monkeypatch.setattr(offline, 'fits_in_memory', lambda *args: False)
    with inspect_scope(), PackWriter(tmp_path/'pt', shard_bytes=tasks[0].size) as writer:
        scope = stage.active_scope()
        with pytest.raises(Stage1Error, match='QP PT derivation'):
            stage.stage_templates(ctx, writer, tasks, recipe='r', expected=digest([r.sha256 for r in reversed(expected)]))
        assert not writer.entries and not scope.pt_refs[writer] and not list(writer.directory.iterdir())
        result = stage.stage_templates(ctx, writer, tasks, recipe='r', expected=digest([r.sha256 for r in expected]))
        assert result == [(r.sha256, r.size) for r in expected]
    store = ContentStore(writer.directory)
    store.verify_all_shards()
    assert [store.read_bytes(*pair) for pair in result] == [r.data for r in expected]


@native
def test_signed_d3_multishard_spool_controls_and_gate(tmp_path, monkeypatch):
    from hefra._native import offline
    from hefra.stage1 import _native_artifact as artifact, native as stage
    from test_region_c2s_lowering import build_signed
    monkeypatch.setenv('HEFRA_COMPILER_BACKEND', 'native')
    monkeypatch.setenv('HEFRA_PACK_THRESHOLD', '0')
    monkeypatch.setattr(stage, '_pack_writer', lambda d: PackWriter(d, shard_bytes=1 << 20))
    check, checked = artifact.verify_qp_store, []

    def verify(a):
        checked.append(a.root_digest)
        return check(a)

    monkeypatch.setattr(artifact, 'verify_qp_store', verify)
    monkeypatch.setenv('HEFRA_JOBS', '1')
    reference = build_signed(tmp_path)
    monkeypatch.setattr(offline, 'fits_in_memory', lambda *args: False)
    monkeypatch.setenv('HEFRA_JOBS', '4')
    actual = build_signed(tmp_path)
    assert checked == [reference.root_digest, actual.root_digest]
    assert reference.root_digest == actual.root_digest and _files(reference.root) == _files(actual.root)
    assert len(list((actual.root/'pt').glob('*.pack'))) > 4
    ContentStore(actual.root/'pt').verify_all_shards()
    with actual.module.context:
        asm = [v.operation.get_asm(print_generic_op_form=True, enable_debug_info=False)
               for v in actual.module.body.operations]
    assert actual.manifest['bootstrap']['expansion_sha256'] == sha256(canonical_json(asm)).hexdigest()


@native
@pytest.mark.parametrize('single', [True, False])
def test_asm_digest_matches_prior_encoding_across_escape_boundaries(single):
    from hefra.stage1._native_artifact import _bootstrap_record
    texts = ['a' * ((1 << 20) - 1) + '\\"\n\r\t\b\f\0中🤖']
    if not single:
        texts.extend(['', '\u001f"', 'xyz\\'])

    def view(text):
        def get_asm(*, print_generic_op_form, enable_debug_info):
            assert print_generic_op_form and not enable_debug_info
            return text
        return SimpleNamespace(operation=SimpleNamespace(get_asm=get_asm))

    block = SimpleNamespace(operations=list(map(view, texts)))
    fn = SimpleNamespace(parent=SimpleNamespace(regions=[SimpleNamespace(blocks=[block])]))
    before = texts[0].encode() if single else canonical_json(texts)
    assert _bootstrap_record(fn, []) == dict(plans=[], expansion_sha256=sha256(before).hexdigest())


@native
def test_qp_io_credit_not_held_while_hashing_and_first_error(tmp_path, monkeypatch):
    from hefra.stage1 import Stage1Error, _cpp_stage1 as cpp, _native_c2s as c2s
    # Isolate the file phase; test_signed_d3_multishard_spool_controls_and_gate
    # exercises the real control/handle snapshot and both structural gates.
    artifact = SimpleNamespace(root=tmp_path, context=None, manifest={'regions': {}, 'pt_blobs': []})
    store = ContentStore(tmp_path/'pt')
    data = [b'first', b'second']
    handles = [(str(i), store.put_bytes(x), len(x)) for i, x in enumerate(data)]
    monkeypatch.setattr(c2s, 'checked_layers', lambda *args: ())
    monkeypatch.setattr(cpp, 'qp_handles', lambda *args: handles)
    monkeypatch.setattr(cpp, '_limits', lambda: CompileLimits(2, 4 << 20, io_depth=1))
    barrier = Barrier(2, timeout=5)

    class Hash:
        def __init__(self):
            self.h = sha256()

        def update(self, part):
            barrier.wait()  # deadlocks if one IO credit still serializes SHA
            self.h.update(part)

        def hexdigest(self):
            return self.h.hexdigest()

    monkeypatch.setattr(cpp, 'sha256', Hash)
    assert cpp._verify_qp_files(artifact)
    first, second = (store.path(h) for _, h, _ in handles)
    # Swap the name between two chunks. Finish the original open stream,
    # then refuse the replacement on the next independent verification.
    swapped = False

    class Swap(Hash):
        def update(self, part):
            nonlocal swapped
            self.h.update(part)
            if not swapped:
                swapped = True
                replacement = tmp_path/'replacement'
                replacement.write_bytes(b'other')
                replacement.replace(first)

    monkeypatch.setattr(cpp, 'sha256', Swap)
    monkeypatch.setattr(cpp, '_limits', lambda: CompileLimits(2, 2))
    assert cpp._verify_qp_files(artifact) and swapped
    monkeypatch.setattr(cpp, 'sha256', sha256)
    second.unlink()
    for memory in (2, 4 << 20):
        monkeypatch.setattr(cpp, '_limits', lambda: CompileLimits(2, memory))
        with pytest.raises(Stage1Error, match='noncanonical C2S QP PT payload'):
            cpp._verify_qp_files(artifact)
