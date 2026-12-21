"""Cache identity and I/O regressions without the native compiler or GPU."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from hefra import cache


def digest(data):
    return sha256(data).hexdigest()


D1 = digest(b"one")
D2 = digest(b"two")
U64 = "canonical_u64_le"
U32 = "canonical_u32_le"
RAW = {"sha256": D1, "shape": [4], "dtype": "f64"}
ROUTE_B = {"semantic_id": "black-box@1", "route": "B", "contract_sha256": D1,
           "numerical_transfer_sha256": D2, "authorization_policy": {"research": True},
           "logical_import": "black-box"}
ROUTE_A = {k: v for k, v in ROUTE_B.items() if k != "logical_import"} | {
    "route": "A", "rns_template_sha256": D1}
RECIPE = {"recipe_id": "poly@1", "recipe_sha256": D1, "coefficients_sha256": D1,
          "template_sha256": D1, "evidence_sha256": D1}
STAGE1 = dict(source_ir="module {}", raw_weights=[RAW], input_contract={"max_abs_bound": 4, "error": 0.1},
              output_budget={"error": 0.2}, orchestration_contract={}, parameter_catalog={"bits": 60},
              basis_at_level=[["q0", "q1"], ["q0"]], security_policy={"bits": 128}, rel_tol=1e-4,
              rn64_version="v1", planning_version="v1", analysis_version="v1", encoder_convention="v1",
              nonlinear_recipes=[RECIPE], custom_calls=[ROUTE_A, ROUTE_B],
              passes=[{"name": "plan", "options": {"level": 1}}, {"name": "lower", "options": {}}],
              extensions={"poly": "build1"}, hefra_build_id="build1")
COEFF = dict(raw_sha256=D1, raw_dtype="f64", raw_shape=[4], context_id="ctx1", slot_map=[0, 1],
             scale_bits="4270000000000000", encoder_ver="v1", coeff_format="i64")
PT = dict(coeff_key=cache.coeff_key(**COEFF), ordered_prime_ids=["q0", "q1"], residue_format=U64,
          domain="ntt", physical_layout={"layout": "limb-major"})
KERNEL = dict(external_kind="so", kernel_bytes=b"code1", sidecar_bytes=b"sidecar1",
              dispatch_abi_version=1, bindings=["out", "in"], aliasing={"inplace": False},
              binding_format=[U64, U64], launch={"grid": [1, 1, 1]}, triple="x86_64-linux-gnu",
              isa="x86-64-v2", sm=None, feature_flags=["sse4.2"], codegen_options={"opt": 2},
              toolchain_fingerprint="llvm1", build_profile="aot-cpu")
PLAN = dict(stage1_root_sha256=D1, target={"name": "cpu"}, topology={"links": []},
            domain_rank_order={"mesh": ["cpu0", "cpu1"]}, placement={}, profile={"v": 1},
            residue_format=U64, reduction_width_policy={"width": 64}, plain_encode="auto", planner_version="v1",
            providers=[], budgets={"memory_bytes": 4096, "workspace_bytes": 256, "inflight_slots": 2},
            communication={"algorithm": "limb"}, scheduler_version="v1", packer_version="v1", vm_version="v1",
            kernel_refs=[D1], derived_blob_refs=[D1], import_signatures={"host": D1}, hefra_build_id="build1")
BINDING = dict(provider_id="cpu-provider@1", entry="run", contract_sha256=D1, numerical_transfer_sha256=D2,
               static_parameters={"rounds": 20}, catalog_sha256=D1,
               ports=[{"prime_ids": ["q0", "q1"], "scale_bits": COEFF["scale_bits"]}],
               target={"triple": KERNEL["triple"], "isa": KERNEL["isa"]}, binding_format=KERNEL["binding_format"])


class CanonicalAndKeyTests(unittest.TestCase):
    def assert_changes(self, builder, args, **changes):
        key = builder(**args)
        self.assertRegex(key, r"^[0-9a-f]{64}$")
        for field, value in changes.items():
            with self.subTest(builder=builder.__name__, changed=field):
                self.assertNotEqual(key, builder(**(args | {field: value})))

    def test_canonical_json(self):
        self.assertEqual(cache.canonical_json({"z": [1, False], "a": "é"}),
                         '{"a":"é","z":[1,false]}'.encode())
        self.assertEqual(cache.canonical_json({"a": "é", "z": (1, False)}),
                         cache.canonical_json({"z": [1, False], "a": "é"}))
        self.assertNotEqual(cache.canonical_json([1, 2]), cache.canonical_json([2, 1]))
        cycle = []
        cycle.append(cycle)
        for invalid in ({"nested": {1: True}}, [float("nan")], [float("inf")], {"a": set()}, cycle):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                cache.canonical_json(invalid)

    def test_stage1_sensitive_to_logical_contracts_and_fingerprints(self):
        self.assert_changes(cache.stage1_key, STAGE1, source_ir="module @different {}",
                            raw_weights=[dict(RAW, sha256=D2)], input_contract={"error": 0.5},
                            output_budget={"error": 0.4}, orchestration_contract={"host": "call"},
                            parameter_catalog={"bits": 32}, basis_at_level=[["q0"]],
                            security_policy={"bits": 192}, rel_tol=1e-3, rn64_version="v2",
                            planning_version="v2", analysis_version="v2", encoder_convention="v2",
                            nonlinear_recipes=[dict(RECIPE, evidence_sha256=D2)],
                            custom_calls=[dict(ROUTE_A, rns_template_sha256=D2), ROUTE_B],
                            passes=STAGE1["passes"][::-1], extensions={"poly": "build2"}, hefra_build_id="build2")
        for field, value in (("sha256", D2), ("shape", [2, 2]), ("dtype", "f32")):
            self.assert_changes(cache.stage1_key, STAGE1, raw_weights=[RAW | {field: value}])
        for field in ("recipe_sha256", "coefficients_sha256", "template_sha256", "evidence_sha256"):
            self.assert_changes(cache.stage1_key, STAGE1, nonlinear_recipes=[RECIPE | {field: D2}])
        for field, value in (("contract_sha256", D2), ("numerical_transfer_sha256", D1),
                             ("authorization_policy", {"research": False}), ("logical_import", "other")):
            self.assert_changes(cache.stage1_key, STAGE1, custom_calls=[ROUTE_A, ROUTE_B | {field: value}])

    def test_coeff_and_pt_are_separate_and_scale_is_bit_exact(self):
        self.assert_changes(cache.coeff_key, COEFF, raw_sha256=D2, raw_dtype="f32", raw_shape=[2, 2],
                            context_id="ctx2", slot_map=[1, 0], scale_bits="4270000000000001", encoder_ver="v2")
        self.assert_changes(cache.pt_key, PT, coeff_key=cache.coeff_key(**(COEFF | {"scale_bits": "4270000000000001"})),
                            ordered_prime_ids=["q1", "q0"], residue_format=U32, domain="coeff",
                            physical_layout={"layout": "coeff-major"})
        for invalid in (0, 1.0, "4270000", "3FF0000000000000", "7ff0000000000000", "7ff0000000000001",
                        "0000000000000000", "8000000000000000", "bff0000000000000"):
            with self.subTest(scale=invalid), self.assertRaisesRegex(ValueError, "scale_bits"):
                cache.coeff_key(**(COEFF | {"scale_bits": invalid}))
        with self.assertRaisesRegex(ValueError, "coeff_format"):
            cache.coeff_key(**(COEFF | {"coeff_format": "u64"}))

    def test_kernel_covers_code_contract_and_target(self):
        self.assert_changes(cache.kernel_key, KERNEL, external_kind="cubin", kernel_bytes=b"code2",
                            sidecar_bytes=b"sidecar2", dispatch_abi_version=2, bindings=["in", "out"],
                            aliasing={"inplace": True}, binding_format=[U32, U32], launch={"grid": [2, 1, 1]},
                            triple="aarch64-linux-gnu", isa="v3", sm=90, feature_flags=["avx"],
                            codegen_options={"opt": 3}, toolchain_fingerprint="llvm2", build_profile="aot-cuda")
        generated = {k: v for k, v in KERNEL.items() if k not in {"external_kind", "kernel_bytes", "sidecar_bytes"}}
        self.assert_changes(cache.kernel_key, generated | {"executable_ir": "module {}"}, executable_ir="module @other {}")
        for malformed in (generated, KERNEL | {"executable_ir": "module {}"}, KERNEL | {"sidecar_bytes": D1}):
            with self.assertRaises(ValueError):
                cache.kernel_key(**malformed)

    def test_plan_covers_normalized_configuration_and_dependencies(self):
        self.assert_changes(cache.plan_key, PLAN, stage1_root_sha256=D2, target={"name": "cpu2"},
                            topology={"links": ["a->b"]}, domain_rank_order={"mesh": ["cpu1", "cpu0"]},
                            placement={"rank": 1}, profile={"v": 2}, residue_format=U32,
                            reduction_width_policy={"width": 32}, plain_encode="offline_rns", planner_version="v2",
                            budgets=PLAN["budgets"] | {"inflight_slots": 1}, communication={"algorithm": "digit"},
                            scheduler_version="v2", packer_version="v2", vm_version="v2", kernel_refs=[D2],
                            derived_blob_refs=[D2], import_signatures={"host": D2}, hefra_build_id="build2")
        self.assertEqual(cache.stage1_key(**STAGE1),
                         cache.stage1_key(**dict(reversed(list(STAGE1.items())))))
        self.assertEqual(cache.plan_key(**PLAN), cache.plan_key(**(PLAN | {
            "budgets": dict(reversed(list(PLAN["budgets"].items())))})))

    def test_stage1_root_depends_only_on_control_bytes_and_blob_references(self):
        artifacts = {"model.mlir": b"module {}", "interface.json": b"{}"}
        args = {"control_artifacts": artifacts, "blob_refs": [dict(RAW, size=32)]}
        self.assertEqual(cache.stage1_root_digest(**args), cache.stage1_root_digest(**(args | {
            "control_artifacts": dict(reversed(list(artifacts.items())))})))
        self.assert_changes(cache.stage1_root_digest, args, control_artifacts=artifacts | {"interface.json": b"[]"},
                            blob_refs=[dict(RAW, size=64)])

    def test_missing_unknown_and_wrong_layer_fields_are_rejected(self):
        cases = [(cache.stage1_key, STAGE1), (cache.coeff_key, COEFF), (cache.pt_key, PT),
                 (cache.kernel_key, KERNEL), (cache.plan_key, PLAN)]
        for builder, kwargs in cases:
            for name in kwargs:
                if name in ("coeff_format", "external_kind", "kernel_bytes", "sidecar_bytes"):
                    continue  # The i64 default and Kernel's alternative source modes are tested separately.
                with self.subTest(builder=builder.__name__, missing=name), self.assertRaises(TypeError):
                    builder(**{k: v for k, v in kwargs.items() if k != name})
            with self.subTest(builder=builder.__name__), self.assertRaises(TypeError):
                builder(**kwargs, extra=None)
        for name in ("residue_format", "provider_approvals"):
            with self.assertRaises(TypeError):
                cache.stage1_key(**(STAGE1 | {name: U32}))
        for name in ("rel_tol", "residue_format", "ordered_prime_ids"):
            with self.assertRaises(TypeError):
                cache.coeff_key(**(COEFF | {name: 0}))
        with self.assertRaises(ValueError):
            cache.stage1_key(**(STAGE1 | {"raw_weights": [dict(RAW, mtime_ns=0)]}))
        with self.assertRaises(ValueError):
            cache.stage1_key(**(STAGE1 | {"custom_calls": [dict(ROUTE_B, approval_record_sha256=D1)]}))
        for invalid in ({"budgets": {"memory_bytes": 0}}, {"import_signatures": {"host": "not a hash"}},
                        {"domain_rank_order": {"mesh": ["cpu0", "cpu0"]}}):
            with self.assertRaises(ValueError):
                cache.plan_key(**(PLAN | invalid))
        with self.assertRaises(ValueError):
            cache.kernel_key(**(KERNEL | {"binding_format": None}))
        with self.assertRaises(ValueError):
            cache.pt_key(**(PT | {"ordered_prime_ids": ["q0", "q0"]}))


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.source = {"kernel_bytes": KERNEL["kernel_bytes"], "sidecar_bytes": KERNEL["sidecar_bytes"],
                       "binding": BINDING}
        self.subject = cache.provider_approval_subject(**self.source)
        self.approvals = {self.subject: {"status": "approved", "revision": 1}}

    def identity(self, **changes):
        inputs = dict(self.source, trusted_approvals=self.approvals, approval_policy_sha256=D1,
                      callsite_conclusion="Proven Safe")
        return cache.provider_plan_identity(**(inputs | changes))

    def test_m0_provider_replacement_keeps_stage1_but_invalidates_kernel_and_plan(self):
        s1_key = cache.stage1_key(**STAGE1)
        safe = self.identity()
        plan = cache.plan_key(**(PLAN | {"providers": [safe]}))
        with tempfile.TemporaryDirectory() as root:
            library = Path(root) / "provider.so"
            library.write_bytes(self.source["kernel_bytes"])
            before = cache.kernel_key(**(KERNEL | {"kernel_bytes": library.read_bytes()}))
            library.write_bytes(b"code2")  # same provider name, version, size and ABI fixture
            replacement = library.read_bytes()
            after = cache.kernel_key(**(KERNEL | {"kernel_bytes": replacement}))
            unknown = self.identity(kernel_bytes=replacement)
        self.assertEqual(cache.stage1_key(**STAGE1), s1_key)
        self.assertNotEqual(before, after)
        self.assertNotEqual(cache.plan_key(**(PLAN | {"providers": [unknown]})), plan)
        self.assertEqual(cache.plan_numerical_conclusion("Proven Safe", providers=[safe]), "Proven Safe")
        self.assertEqual(cache.plan_numerical_conclusion("Proven Safe", providers=[unknown]), "Unknown")

    def test_subject_binds_actual_sidecar_and_every_binding_field(self):
        self.assertEqual(self.identity(sidecar_bytes=b"changed")["numerical_conclusion"], "Unknown")
        for field, value in {"provider_id": "other", "entry": "run2", "contract_sha256": D2,
                             "numerical_transfer_sha256": D1, "static_parameters": {"rounds": 19},
                             "catalog_sha256": D2, "ports": [{"prime_ids": ["q1", "q0"],
                                                               "scale_bits": COEFF["scale_bits"]}],
                             "target": {"isa": "v3"}, "binding_format": [U32, U32]}.items():
            with self.subTest(field=field):
                changed = self.identity(binding=BINDING | {field: value})
                self.assertNotEqual(self.subject, changed["subject_sha256"])
                self.assertEqual(changed["numerical_conclusion"], "Unknown")
        different_scale = dict(BINDING["ports"][0], scale_bits="4270000000000001")
        self.assertEqual(self.identity(binding=BINDING | {"ports": [different_scale]})["numerical_conclusion"],
                         "Unknown")

    def test_approval_revision_policy_and_revocation_invalidate_plan(self):
        def key(provider):
            return cache.plan_key(**(PLAN | {"providers": [provider]}))

        current = self.identity()
        revised = self.identity(trusted_approvals={self.subject: {"status": "approved", "revision": 2}})
        self.assertEqual(revised["numerical_conclusion"], "Proven Safe")
        self.assertNotEqual(key(current), key(revised))
        self.assertNotEqual(key(current), key(self.identity(approval_policy_sha256=D2)))
        for approvals in ({}, {self.subject: {"status": "revoked", "revision": 2}}):
            revoked = self.identity(trusted_approvals=approvals)
            self.assertEqual(revoked["numerical_conclusion"], "Unknown")
            self.assertNotEqual(key(current), key(revoked))
            with self.assertRaisesRegex(ValueError, "unapproved"):
                key(dict(revoked, numerical_conclusion="Proven Safe"))
        for status in ("Unknown", "Proven Broken"):
            self.assertEqual(self.identity(callsite_conclusion=status)["numerical_conclusion"], status)
            self.assertEqual(cache.plan_numerical_conclusion(status, providers=[current]), status)


class FileCacheTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "weights.f64"
        self.source.write_bytes(b"abcd")
        self.index_path = self.root / "cache" / "stat_index.json"
        self.index = cache.StatIndex(self.index_path)
        self.store = cache.ContentStore(self.root / "model.s1" / "raw_blobs")

    def fake_clock(self, *, stable):
        now = self.source.stat().st_ctime_ns + (self.index.racy_window_ns + 1 if stable else 0)
        return mock.patch.object(cache.time, "time_ns", return_value=now)

    def test_persistent_stable_hit_reads_zero_payload_and_canonicalizes_path(self):
        alias = self.root / "alias"
        alias.symlink_to(self.source.name)
        with self.fake_clock(stable=True):
            self.assertEqual(self.index.digest(alias), digest(b"abcd"))
        # A fresh instance reads the persisted metadata and must not enter the data path.
        with mock.patch.object(cache, "_stream_digest", side_effect=AssertionError("payload read")):
            self.assertEqual(cache.StatIndex(self.index_path).digest(self.source), digest(b"abcd"))
        self.assertIn(str(self.source.resolve()), next(iter(json.loads(self.index_path.read_bytes())["mounts"].values())))

    def test_same_tick_equal_size_edit_does_not_reuse_racy_digest(self):
        before_key = cache.stage1_key(**(STAGE1 | {"raw_weights": [dict(RAW, sha256=digest(b"abcd"))]}))
        # Simulate identical ctime/mtime/size from a coarse timestamp filesystem.
        with mock.patch.object(cache, "_snapshot", return_value={
            "dev": 1, "ino": 2, "size": 4, "mtime_ns": 10, "ctime_ns": 10,
        }), mock.patch.object(cache.time, "time_ns", return_value=10):
            self.assertEqual(self.index.digest(self.source), digest(b"abcd"))
            self.source.write_bytes(b"wxyz")
            # Even after the clock advances, the earlier racy digest is not trusted.
            with mock.patch.object(cache.time, "time_ns", return_value=11 + self.index.racy_window_ns):
                updated = self.index.digest(self.source)
            with mock.patch.object(cache, "_stream_digest", side_effect=AssertionError("payload read")):
                self.assertEqual(self.index.digest(self.source), updated)
        self.assertEqual(updated, digest(b"wxyz"))
        self.assertNotEqual(cache.stage1_key(**(STAGE1 | {"raw_weights": [dict(RAW, sha256=updated)]})), before_key)

    def test_mount_scope_change_and_source_metadata_change_are_misses(self):
        with mock.patch.object(cache, "_mount_scope", return_value="one"), self.fake_clock(stable=True):
            self.index.digest(self.source)
        with mock.patch.object(cache, "_mount_scope", return_value="other"), self.fake_clock(stable=True):
            with mock.patch.object(cache, "_stream_digest", wraps=cache._stream_digest) as read:
                self.index.digest(self.source)
                self.assertEqual(read.call_count, 1)
            self.assertEqual(set(json.loads(self.index_path.read_bytes())["mounts"]), {"one", "other"})
        replacement = self.source.with_suffix(".new")
        replacement.write_bytes(b"wxyz")
        replacement.replace(self.source)
        with mock.patch.object(cache, "_mount_scope", return_value="one"):
            self.assertEqual(self.index.digest(self.source), digest(b"wxyz"))

    def test_ctime_is_checked_even_when_mtime_and_size_match(self):
        before = {"dev": 1, "ino": 2, "size": 4, "mtime_ns": 10, "ctime_ns": 11}
        with mock.patch.object(cache.time, "time_ns", return_value=20 + self.index.racy_window_ns):
            with mock.patch.object(cache, "_snapshot", return_value=before):
                self.assertEqual(self.index.digest(self.source), digest(b"abcd"))
            self.source.write_bytes(b"wxyz")
            with mock.patch.object(cache, "_snapshot", return_value=dict(before, ctime_ns=12)):
                self.assertEqual(self.index.digest(self.source), digest(b"wxyz"))

    def test_corrupt_stat_index_is_regenerated(self):
        self.index_path.parent.mkdir()
        self.index_path.write_bytes(b'{"version":1,"mounts":NaN}')
        with self.fake_clock(stable=True):
            self.assertEqual(self.index.digest(self.source), digest(b"abcd"))
        self.assertTrue(json.loads(self.index_path.read_bytes())["mounts"])

    def test_stat_index_copy_reads_once_even_on_hit(self):
        with self.fake_clock(stable=True):
            raw = self.index.digest(self.source)
        with mock.patch.object(cache, "_stream_digest", wraps=cache._stream_digest) as read:
            self.assertEqual(self.index.digest(self.source, store=self.store), raw)
            self.assertEqual(read.call_count, 1)
        self.assertNotEqual(self.source.stat().st_ino, self.store.path(raw).stat().st_ino)
        self.source.write_bytes(b"wxyz")
        self.assertEqual(self.store.path(raw).read_bytes(), b"abcd")

    def test_streaming_mutation_is_not_published(self):
        read = cache._stream_digest

        def mutate(stream, *args, **kwargs):
            result = read(stream, *args, **kwargs)
            self.source.write_bytes(b"longer")
            return result

        for store in (None, self.store):
            self.source.write_bytes(b"abcd")
            with mock.patch.object(cache, "_stream_digest", side_effect=mutate):
                with self.assertRaisesRegex(cache.CacheError, "raw source changed"):
                    self.index.digest(self.source, store=store)
            self.assertFalse(self.index_path.exists())
        self.assertEqual(list(self.store.directory.iterdir()), [])

    def test_content_store_deduplicates_concurrent_writes_without_replacing_file(self):
        data = b"abcd"
        with ThreadPoolExecutor(max_workers=4) as workers:
            results = list(workers.map(lambda _: self.store.put(io.BytesIO(data), expected_size=4), range(8)))
        raw = digest(data)
        self.assertEqual(results, [raw] * 8)
        blob = self.store.directory / f"{raw}.bin"
        first = blob.stat()
        self.assertEqual(self.store.put(io.BytesIO(data), expected_sha256=raw), raw)
        self.assertEqual(blob.stat().st_ino, first.st_ino)
        self.assertEqual(blob.read_bytes(), data)
        self.assertEqual(list(self.store.directory.iterdir()), [blob])

    def test_store_mismatches_and_failed_stream_leave_no_partial_file(self):
        for kwargs in ({"expected_size": 3}, {"expected_size": 5}, {"expected_sha256": D2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(cache.CacheError):
                self.store.put(io.BytesIO(b"abcd"), **kwargs)
        stream = mock.Mock()
        stream.read.side_effect = (b"abcd", OSError("read failed"))
        with self.assertRaisesRegex(OSError, "read failed"):
            self.store.put(stream)
        self.assertEqual(list(self.store.directory.iterdir()), [])
        damaged = self.store.path(digest(b"abcd"))
        damaged.write_bytes(b"bad length")
        with self.assertRaisesRegex(cache.CacheError, "length mismatch"):
            self.store.put(io.BytesIO(b"abcd"))
        self.assertEqual(damaged.read_bytes(), b"bad length")
        self.assertEqual(list(self.store.directory.iterdir()), [damaged])

    def test_validate_only_metadata_and_spans(self):
        raw = self.store.put(io.BytesIO(b"abcd"))
        with mock.patch.object(Path, "open", side_effect=AssertionError("blob opened")):
            self.assertEqual(self.store.validate(raw, 4, offset=1, length=3), self.store.path(raw))
            self.store.validate(raw, 4, offset=4, length=0)
            for offset, length in ((3, 2), (5, None), (-1, 0), (0, -1)):
                with self.assertRaises(ValueError):
                    self.store.validate(raw, 4, offset=offset, length=length)
            with self.assertRaisesRegex(cache.CacheError, "length mismatch"):
                self.store.validate(raw, 5)
            with self.assertRaisesRegex(cache.CacheError, "missing blob"):
                self.store.validate(D1, 4)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.store.validate("../bad", 4)
        self.store.path(raw).unlink()
        self.store.path(raw).symlink_to(self.source)
        with self.assertRaisesRegex(cache.CacheError, "not a regular blob"):
            self.store.validate(raw, 4)

    def test_m0_cache_primitives_reload_without_sources_or_payload_reads(self):
        raw = self.index.digest(self.source, store=self.store)
        front_end = self.root / "model.py"
        front_end.write_text("frontend")
        control = self.store.directory.parent / "model.mlir"
        control.write_bytes(b"module {}")
        manifest = self.store.directory.parent / "refs.json"
        refs = [dict(RAW, sha256=raw, size=4)]
        manifest.write_bytes(cache.canonical_json(refs))
        root = cache.stage1_root_digest(control_artifacts={control.name: control.read_bytes()}, blob_refs=refs)
        front_end.unlink()
        self.source.unlink()
        output = subprocess.check_output([sys.executable, "-B", "-c", """
import json
from pathlib import Path
import sys
from unittest import mock
from hefra.cache import ContentStore, stage1_root_digest
control, manifest, blobs = map(Path, sys.argv[1:])
refs = json.loads(manifest.read_bytes())
control_bytes = control.read_bytes()
with mock.patch.object(Path, 'open', side_effect=AssertionError('blob opened')):
    for ref in refs:
        ContentStore(blobs).validate(ref['sha256'], ref['size'])
    print(stage1_root_digest(control_artifacts={control.name: control_bytes}, blob_refs=refs))
""", str(control), str(manifest), str(self.store.directory)],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, sys.path))}, text=True)
        self.assertEqual(output.strip(), root)

    def test_store_put_bytes_and_staging_durability(self):
        staging = cache.ContentStore(self.root / "staging", durable=False)
        with self.assertRaises(ValueError):
            cache.ContentStore(self.root / "bad", durable=1)
        data = b"hefra-fast-blob"
        expected = digest(data)
        with mock.patch("os.fsync") as fsync_mock:
            got = staging.put_bytes(data, expected_size=len(data))
            self.assertEqual(got, expected)
            self.assertEqual(fsync_mock.call_count, 0)
            # Second call hits existing blob without temp file or fsync.
            self.assertEqual(staging.put_bytes(data, verified_sha256=expected, expected_size=len(data)), expected)
            self.assertEqual(fsync_mock.call_count, 0)
            staging.sync()
            self.assertEqual(fsync_mock.call_count, 1)
        self.assertEqual(staging.path(expected).read_bytes(), data)
        for kwargs in ({"expected_size": len(data) - 1}, {"expected_sha256": D2}):
            with self.assertRaises(cache.CacheError):
                staging.put_bytes(data, **kwargs)
        with self.assertRaises(cache.CacheError):
            staging.put_bytes("not-bytes")  # type: ignore[arg-type]
        with mock.patch("os.fsync") as durable_fsync:
            durable_store = cache.ContentStore(self.root / "durable")
            self.assertEqual(durable_store.put_bytes(data), expected)
            self.assertEqual(durable_fsync.call_count, 1)
