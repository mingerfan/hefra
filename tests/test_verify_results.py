import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_results.py"


class VerifyResultsCLITest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _write(self, name: str, data: bytes | str) -> Path:
        path = self.root / name
        path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
        return path

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False)
        self.assertNotIn("Traceback", proc.stdout + proc.stderr)
        return proc

    def _assert_incomp(self, *args: str) -> None:
        res = self._run(*args)
        self.assertEqual((res.returncode, "INCOMPARABLE" in res.stdout), (2, True), res.stdout)

    def test_raw_match_and_first_diff(self) -> None:
        raw32 = struct.pack("<4I", 1, 2, 3, 0xFFFFFFFF)
        r32, g32 = self._write("r32.bin", raw32), self._write("g32.bin", raw32)
        h32 = hashlib.sha256(raw32).hexdigest()
        res = self._run(
            "raw", str(r32), str(g32), "--bits", "32", "--n", "2", "--limbs", "2", "--components", "1",
            "--ref-id", "ct0", "--got-id", "ct0", "--ref-sha256", h32.upper(), "--got-sha256", h32,
        )
        self.assertEqual((res.returncode, "MATCH" in res.stdout, "identity unverified" in res.stdout), (0, True, False), res.stdout)

        vals = list(range(24))
        vals[19] = (1 << 63) + 5
        b64 = struct.pack("<24Q", *vals)
        r64 = self._write("r64.bin", b64)
        h64 = hashlib.sha256(b64).hexdigest()
        same = self._run("raw", str(r64), str(r64), "--bits", "64", "--n", "4", "--limbs", "3", "--components", "2", "--ref-sha256", h64)
        self.assertEqual((same.returncode, "identity unverified" in same.stdout), (0, True), same.stdout)

        vals[19] = (1 << 63) + 9
        g64 = self._write("g64.bin", struct.pack("<24Q", *vals))
        diff = self._run("raw", str(r64), str(g64), "--bits", "64", "--n", "4", "--limbs", "3", "--components", "2")
        self.assertEqual(diff.returncode, 1, diff.stdout)
        for token in ("component=1 limb=1 j=3", str((1 << 63) + 5), str((1 << 63) + 9)):
            self.assertIn(token, diff.stdout)

    def test_raw_incomparable(self) -> None:
        empty = self._write("empty.bin", b"")
        short = self._write("short.bin", struct.pack("<2I", 1, 2))
        extra = self._write("extra.bin", struct.pack("<5I", 1, 2, 3, 4, 5))
        tail = ("--limbs", "1", "--components", "1")
        for a, b, bits, n in (
            (empty, empty, "32", "2"), (short, short, "32", "4"), (extra, extra, "32", "4"),
            (short, short, "16", "2"), (short, short, "32", "0"), (self.root / "missing.bin", short, "32", "2"),
        ):
            self._assert_incomp("raw", str(a), str(b), "--bits", bits, "--n", n, *tail)

    def test_numeric_match_fail_and_count(self) -> None:
        ref = self._write("ref.json", json.dumps([1.0, 2.0]))
        got = self._write("got.json", json.dumps([[1.0, 1e-4], [2.0, -3e-4]]))
        ok = self._run("numeric", str(ref), str(got), "--atol", "5e-4", "--count", "2", "--ref-id", "s1", "--got-id", "s1")
        self.assertEqual((ok.returncode, "MATCH" in ok.stdout, "index=1" in ok.stdout), (0, True, True), ok.stdout)
        self.assertNotIn("identity unverified", ok.stdout)
        bad = self._run("numeric", str(ref), str(got), "--atol", "2e-4")
        self.assertEqual((bad.returncode, "FAIL" in bad.stdout, "index=1" in bad.stdout), (1, True, True), bad.stdout)
        self.assertIn("identity unverified", bad.stdout)
        self._assert_incomp("numeric", str(ref), str(ref), "--atol", "0", "--count", "4")

    def test_numeric_invalid_and_identity_sha256(self) -> None:
        ok = self._write("ok.json", "[1.0, 2.0]")
        self._assert_incomp()
        for i, txt in enumerate((
            "[]", "[1.0]", "[NaN, 1.0]", "[Infinity, 1.0]", "[1e400, 1.0]",
            "[true, 1.0]", "[[1.0, false], 2.0]", "[[1.0, 2.0, 3.0], 2.0]", '{"a": 1}', "bad-json",
        )):
            self._assert_incomp("numeric", str(ok), str(self._write(f"b{i}.json", txt)), "--atol", "1e-3")
        for flags in (
            ("--atol", "-0.1"), ("--atol", "nan"), ("--atol", "inf"), ("--atol=-inf",), ("--atol", "1", "--count", "0"),
            ("--atol", "0", "--ref-id", "x"), ("--atol", "0", "--got-id", "x"), ("--atol", "0", "--ref-id", "a", "--got-id", "b"),
            ("--atol", "0", "--ref-id", "", "--got-id", ""), ("--atol", "0", "--ref-id", " ", "--got-id", " "),
            ("--atol", "0", "--ref-sha256", "0" * 64), ("--atol", "0", "--got-sha256", "0" * 64), ("--atol", "0", "--ref-sha256", "zz"),
        ):
            self._assert_incomp("numeric", str(ok), str(ok), *flags)


if __name__ == "__main__":
    unittest.main()
