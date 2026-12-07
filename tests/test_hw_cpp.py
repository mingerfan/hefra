"""HwQuery conformance. Only the binding tests need HEFRA_TEST_NATIVE=1."""

import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
TARGETS = ROOT / "targets"
PROFILE = TARGETS / "default_profile.toml"
U32_MAX = (1 << 32) - 1
U64_MAX = (1 << 64) - 1
# int/int rounds once in Python. float(n)/1000 rounds differently for these.
SIZES = (0, 1, 12_345, (1 << 53) + 3, (1 << 62) + 513, U64_MAX)
KERNEL_SHAPES = ((0, 16), (1, 0), (3, 15), (5, 17), (U32_MAX, 16),
                 (1, U32_MAX), (0, U32_MAX))


@unittest.skipUnless(os.environ.get("HEFRA_TEST_NATIVE") == "1", "requires HEFRA_TEST_NATIVE=1")
class NativeHwQueryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hefra import hw
        cls.hw = hw

    def assert_query_parity(self, q, native):
        self.assertIsInstance(native, self.hw.NativeHwQuery)
        # Dataclass equality includes every device/limits/link field; tuple
        # equality also checks declaration, execution-target and rank order.
        self.assertEqual(native.devices(), q.devices())
        ids = [d.id for d in q.devices()] + ["absent-device"]
        targets = {t for d in q.devices() for t in d.exec_targets}
        targets |= {t + "a" for t in targets} | {"absent-target"}
        for dev in ids:
            with self.subTest(device=dev):
                if dev == "absent-device":
                    for query in (q, native):
                        with self.assertRaises(KeyError):
                            query.device_limits(dev)
                else:
                    self.assertEqual(native.device_limits(dev), q.device_limits(dev))
                for target in targets:
                    self.assertIs(native.supports_exec_target(dev, target), q.supports_exec_target(dev, target), target)
                for op in ("ntt", "base_conv", "absent-op"):
                    for limbs, log_n in KERNEL_SHAPES:
                        args = (dev, op, limbs, log_n)
                        self.assertEqual(native.estimate_kernel_us(*args), q.estimate_kernel_us(*args), args)

        for src in ids:
            for dst in ids:
                with self.subTest(src=src, dst=dst):
                    self.assertEqual(native.query_link(src, dst), q.query_link(src, dst))
                    for size in SIZES:
                        args = (src, dst, size)
                        self.assertEqual(native.estimate_move_us(*args), q.estimate_move_us(*args), args)

        domains = {d["id"] for d in q.normalized["target"]["collective_domains"]}
        for domain in domains | {"gpu_mesh", "absent-domain"}:
            with self.subTest(domain=domain):
                self.assertIs(native.has_collective_domain(domain), q.has_collective_domain(domain))
                self.assertEqual(native.domain_members(domain), q.domain_members(domain))
                for op in ("broadcast", "all_gather", "all_reduce_mod", "absent-op"):
                    for size in SIZES:
                        args = (domain, op, size)
                        self.assertEqual(native.estimate_collective_us(*args), q.estimate_collective_us(*args), args)

    def test_shipped_targets(self):
        for name in ("1x_a800_pcie.toml", "2x_h100_nvlink.toml", "4x_v100_pcie.toml"):
            for profile in (None, PROFILE):
                with self.subTest(target=name, profile=profile):
                    q = self.hw.load_query(TARGETS / name, profile)
                    self.assert_query_parity(q, q.to_native())

    def test_directed_snapshot_outlives_files(self):
        # Deliberately not symmetric, sorted by ID, or single-target. The
        # profile gives costs but must not invent a reverse link or peer access.
        with tempfile.TemporaryDirectory() as tmp:
            target, profile = Path(tmp) / "target.toml", Path(tmp) / "profile.toml"
            target.write_text('''schema_version = 1
name = "directed"
[[devices]]
id = "z-host"
backend = "cpu"
exec_targets = ["second", "first"]
node_id = 7
profile = "cpu-model"
limits = { memory_bytes = 18446744073709551615, compute_units = 3, queues = 5 }
[[devices]]
id = "a-μ"
backend = "cuda"
exec_targets = ["cuda-sm80"]
node_id = 11
profile = "gpu-model"
limits = { memory_bytes = 9007199254740995, compute_units = 13, queues = 17, shared_mem_per_block = 19 }
[[links]]
src = "z-host"
dst = "a-μ"
transport = "host_staged"
peer_access = false
profile_key = "forward"
[[collective_domains]]
id = "ordered"
ordered_members = ["z-host", "a-μ"]
transport = "nccl"
[[collective_domains]]
id = "flipped"
ordered_members = ["a-μ", "z-host"]
transport = "host_staged"
''', encoding="utf-8")
            profile.write_text('''schema_version = 1
[links.forward]
latency_us = 0
bandwidth_gb_per_s = 1
[collectives.nccl.broadcast]
latency_us = 0
bandwidth_gb_per_s = 1
[kernels.gpu-model.ntt]
latency_us = 0.125
us_per_limb_at_log_n_16 = 0.1
''', encoding="utf-8")
            q = self.hw.load_query(target, profile)

        native = q.to_native()
        self.assert_query_parity(q, native)
        self.assertIsNone(native.query_link("a-μ", "z-host"))
        self.assertEqual(native.estimate_move_us("a-μ", "z-host", 1), math.inf)
        size = (1 << 53) + 3
        self.assertEqual(native.estimate_move_us("z-host", "a-μ", size), size / 1000)
        self.assertEqual(native.estimate_collective_us("ordered", "broadcast", size), size / 1000)
        self.assertEqual(native.estimate_kernel_us("a-μ", "ntt", 1, U32_MAX), math.inf)
        self.assertEqual(native.estimate_kernel_us("a-μ", "ntt", 0, U32_MAX), 0.125)

    def test_out_of_range_arguments_do_not_wrap(self):
        q = self.hw.load_query(TARGETS / "2x_h100_nvlink.toml", PROFILE)
        native = q.to_native()
        for method, args in (
            ("estimate_move_us", ("gpu0", "gpu1", -1)),
            ("estimate_collective_us", ("gpu_mesh", "broadcast", U64_MAX + 1)),
            ("estimate_kernel_us", ("gpu0", "ntt", U32_MAX + 1, 16)),
            ("estimate_kernel_us", ("gpu0", "ntt", 1, -1)),
        ):
            for query in (q, native):
                with self.subTest(method=method, args=args, impl=type(query)), self.assertRaises(ValueError):
                    getattr(query, method)(*args)

    def test_reject_invalid_snapshots(self):
        q = self.hw.load_query(TARGETS / "2x_h100_nvlink.toml", PROFILE)
        text = q.to_snapshot_json()
        self.assertEqual(self.hw.NativeHwQuery(text).devices(), q.devices())
        for invalid in ("", "{}", text[:-1], text + "null", text.replace("1", "01", 1),
                        text.encode().replace(b"gpu0", b"\xff")):
            with self.subTest(invalid=repr(invalid)[:50]), self.assertRaises(ValueError):
                self.hw.NativeHwQuery(invalid)

        # Each mutation starts with a fresh, otherwise valid v1 snapshot.
        # Even well-formed JSON must not produce a partial usable query.
        for label, path, bad in (
            ("version", [0], 2), ("no devices", [1], []),
            ("duplicate device", [1, 1, 0], "cpu"),
            ("node overflow", [1, 0, 3], 1 << 32),
            ("memory overflow", [1, 0, 5, 0], 1 << 64),
            ("missing cuda shared memory", [1, 1, 5, 3], None),
            ("dangling link", [2, 0, 1], "unknown"),
            ("peer flag not bool", [2, 0, 3], 1),
            ("duplicate rank", [3, 0, 1], ["gpu0", "gpu0"]),
            ("dangling member", [3, 0, 1], ["ghost"]),
            ("nonfinite latency bits", [4, 0, 1], 0x7ff0000000000000),
            ("zero bandwidth bits", [5, 0, 3], 0),
            ("short kernel cost row", [6, 0], ["gpu", "ntt"]),
        ):
            root = row = json.loads(text)
            for index in path[:-1]:
                row = row[index]
            row[path[-1]] = bad
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.hw.NativeHwQuery(json.dumps(root))


@unittest.skipUnless(shutil.which("c++"), "requires a C++ compiler")
class StandaloneHwQueryTest(unittest.TestCase):
    def build_and_run(self, source, *, cxxflags=(), sources=(), ldflags=()):
        with tempfile.TemporaryDirectory() as tmp:
            main, exe = Path(tmp) / "main.cpp", Path(tmp) / "probe"
            main.write_text(source, encoding="utf-8")
            subprocess.run(["c++", *cxxflags, "-std=c++17", "-UNDEBUG", "-I", ROOT / "include",
                            main, *sources, *ldflags, "-o", exe], check=True)
            subprocess.run([exe], check=True)

    def test_public_headers(self):
        # This translation unit needs neither LLVM headers nor a native DSO.
        self.build_and_run('''
#include "hefra/Hardware/HwQuery.h"
#include "hefra/Hardware/HwQueryCAPI.h"
#include <string_view>
#include <type_traits>
using Create = const char *(*)(HefraHwString, HefraHwQuery **);
static_assert(std::is_same_v<decltype(&hefra_hw_query_create_from_json), Create>);
static_assert(std::is_standard_layout_v<HefraHwString>);
static_assert(offsetof(HefraHwString, data) == 0);
static_assert(offsetof(HefraHwString, size) == sizeof(const char *));
static_assert(std::has_virtual_destructor_v<hefra::hw::HwQuery>);
int main() {
  hefra::hw::Device cpu{"cpu", "cpu", {"llvm-cpu"}, 0, "model", {1024, 2, 1, std::nullopt}};
  HefraHwString prefix{cpu.id.data(), 2};
  return std::string_view(prefix.data, prefix.size) != "cp" || cpu.limits.shared_mem_per_block.has_value();
}
''', cxxflags=["-fno-exceptions", "-fno-rtti"])

    def test_snapshot_with_llvm_support(self):
        # Use installed development files, never configure/build LLVM or MLIR.
        config = os.environ.get("LLVM_CONFIG") or shutil.which("llvm-config")
        if not config:
            config = next((p for d in os.get_exec_path() for p in Path(d).glob("llvm-config-[0-9]*")
                           if os.access(p, os.X_OK)), None)
        cxxflags, ldflags = [], ["-lLLVM"]
        if config:
            def flags(*args):
                return shlex.split(subprocess.check_output([config, *args], text=True))
            cxxflags = flags("--cxxflags")
            try:
                ldflags = flags("--ldflags", "--libs", "support", "--system-libs")
            except subprocess.CalledProcessError as err:
                self.skipTest(f"llvm-config could not locate LLVM Support: {err}")
            libdir = subprocess.check_output([config, "--libdir"], text=True).strip()
            ldflags.append("-Wl,-rpath," + libdir)
        # Some systems ship just the LLVM DSO, or just llvm-config. Probe
        # dependencies alone; never turn a Hefra compilation failure into a skip.
        with tempfile.TemporaryDirectory() as tmp:
            probe = subprocess.run(["c++", *cxxflags, "-std=c++17", "-x", "c++", "-", "-x", "none", *ldflags,
                                    "-o", Path(tmp) / "probe"], capture_output=True, text=True,
                                   input='#include <llvm/Support/JSON.h>\nint main(){return !llvm::json::parse("null");}')
            if probe.returncode:
                self.skipTest("LLVM development headers/libraries unavailable: " + probe.stderr[:300])

        self.build_and_run('''
#include "hefra/Hardware/HwQuerySnapshot.h"
#include "hefra/Hardware/HwQueryCAPI.h"
#include <cassert>
#include <cmath>
#include <stdexcept>
int main() {
  constexpr char json[] = R"([1,[["cpu","cpu",["llvm-cpu"],7,"x",[1024,2,3,null]]],[],[],[],[],[]])";
  hefra::hw::HwQuerySnapshot snapshot(json);
  const hefra::hw::HwQuery &q = snapshot;
  assert(q.devices().at(0).node_id == 7 && q.supports_exec_target("cpu", "llvm-cpu"));
  assert(!q.device_limits("cpu").shared_mem_per_block);
  try { (void)q.device_limits("missing"); return 1; }
  catch (const std::out_of_range &) {}
  assert(q.estimate_move_us("cpu", "cpu", 123) == 0);
  assert(std::isinf(q.estimate_kernel_us("cpu", "ntt", 1, 16)));
  // A length-delimited malformed input must clear even a non-null output.
  HefraHwQuery *out = reinterpret_cast<HefraHwQuery *>(1);
  assert(hefra_hw_query_create_from_json({json, sizeof(json) - 2}, &out) != nullptr && out == nullptr);
}
''', cxxflags=[*cxxflags, "-fexceptions", "-fno-rtti"],
            sources=[ROOT / "src/Hardware/HwQuerySnapshot.cpp", ROOT / "src/Hardware/HwQueryCAPI.cpp"],
            ldflags=ldflags)


if __name__ == "__main__":
    unittest.main()
