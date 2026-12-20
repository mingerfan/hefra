"""Fresh-process CPU dispatch parity. Run with pytest -s for warm kernel medians."""
from hashlib import sha256
import os
from pathlib import Path
import platform
import random
import shutil
import struct
import subprocess
import sys
import tomllib

import pytest

pytestmark = pytest.mark.skipif(os.getenv('HEFRA_TEST_NATIVE') != '1', reason='requires native compiler')
ROOT = Path(__file__).resolve().parents[1]

# Link the actual private objects, not copies rebuilt with host ISA flags. No
# test entry points in the compiler DSO and no LLVM dependency in the runtime.
_PROBE = r'''
#include "Common/CpuFeatures.h"
#include "Common/Sha256Simd.h"
#include "Stage1/Numeric.h"
#include "hefra_rt/rns_kernels.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>

using namespace hefra::compiler;
using namespace hefra::compiler::stage1;
using namespace std;

template<class C> void emit(const C &v) {
  if (!v.empty()) assert(fwrite(v.data(), sizeof(v[0]), v.size(), stdout) == v.size());
}

// Median seconds per batch. Build, plan creation, input generation, output
// checking, and the first warm-up are all outside the timed region.
template<class F> void measure(const string &name, F run) {
  run();
  double times[5];
  for (double &t : times) {
    auto start = chrono::steady_clock::now();
    run();
    t = chrono::duration<double>(chrono::steady_clock::now() - start).count();
  }
  sort(begin(times), end(times));
  fprintf(stderr, "%s %.9f\n", name.c_str(), times[2]);
}

void sha() {
  uint32_t n;
  Sha256Simd stream;
  while (fread(&n, 4, 1, stdin)) {
    vector<uint8_t> storage(n + 1);
    auto *p = storage.data() + 1;
    assert(fread(p, 1, n, stdin) == n);
    emit(Sha256Simd::hash({p, n}));
    stream.init();
    stream.update({});
    for (size_t i = 0; i < n;) {
      size_t len = min<size_t>(n - i, 1 + i % 137);
      stream.update({p + i, len});
      i += len;
    }
    emit(stream.final());
  }
}

void numeric(bool bench) {
  mt19937_64 rng(17);
  for (size_t n : {4096u, 19u}) {
    VectorPool pool(n, 1 << 20);
    Vector x = pool.get(true), y = pool.get(true);
    Bound a, b;
    a.lo = b.lo = -10.; a.hi = b.hi = 10.;
    for (size_t i = 0; i < n; ++i) {
      x->lo[i] = double(int(rng() % 10000) - 5000) / 1024. + .0001;
      y->lo[i] = double(int(rng() % 10000) - 5000) / 2048. + .0002;
      x->hi[i] = x->lo[i] + .015625;
      y->hi[i] = y->lo[i] + .03125;
    }
    auto run = [&](int op, bool broadcast = false) {
      Bound out;
      out.lo = a.real() && b.real() ? -INFINITY : NAN;
      out.coeff = Rational::integer(5);
      Vector v;
      try {
        v = pool.binary(a, x, b, broadcast ? Vector{} : y, out, op < 2, op == 1, op == 3);
      } catch (const AmbiguousZero &) {
        putchar('Z');
        return;
      }
      assert(out.coeff && out.coeff->integerString() == "5");
      putchar(v ? 'V' : 'X');
      emit(array<double, 3>{out.lo, out.hi, out.error});
      if (v) { emit(v->lo); emit(v->hi); }
    };
    if (bench) {
      for (bool sparse : {false, true}) {
        if (sparse)
          for (size_t i = 0; i < n; i += 4) x->lo[i] = x->hi[i] = i % 8 ? -0. : 0.;
        for (bool add : {false, true}) {
          Bound out;
          Vector last;
          measure(string(add ? "add_outward" : "mul_outward") + (sparse ? "_zeros" : ""), [&] {
            for (int i = 0; i < 256; ++i)
              last = pool.binary(a, x, b, y, out, add, false, false);
          });
          emit(last->lo); emit(last->hi);
        }
      }
      return;
    }
    for (int op = 0; op < 4; ++op) { run(op); run(op, true); }
    a.lo = NAN; run(0); run(2);
    b.lo = NAN; run(0); run(2);
    a.lo = b.lo = -10.;
    if (n > 19) continue;
    // A clean vector on either side of exceptional groups, plus a scalar tail.
    const double small = numeric_limits<double>::min(), big = numeric_limits<double>::max();
    const double tiny = numeric_limits<double>::denorm_min();
    for (auto [p, q] : initializer_list<pair<double, double>>{
        {0., -0.}, {-0., 0.}, {tiny, .5}, {-tiny, .5}, {small, .5}, {-small, 1.},
        {1., 0x1p-53}, {1., -1.}, {1., nextafter(-1., 0.)}, {small*2., -small*2.},
        {0x1p-600, 0x1p-600}, {-0x1p-600, 0x1p-440}, {0x1p1023, 2.}, {0x1p1023, 0x1p1023},
        {big, 1.}, {-big, 2.}, {big/2, 2.}, {INFINITY, 0.}, {-INFINITY, 1.}, {NAN, 1.}}) {
      for (size_t i = 4; i < 8; ++i) {
        x->lo[i] = x->hi[i] = p; y->lo[i] = y->hi[i] = q;
        for (int op = 0; op < 4; ++op) run(op);
        x->lo[i] = x->hi[i] = 1.; y->lo[i] = y->hi[i] = .5;
      }
    }
    for (size_t i = 0; i < n; ++i) {
      x->lo[i] = x->hi[i] = i % 2 ? 0. : -0.;
      y->lo[i] = y->hi[i] = 1.;
    }
    run(2);
    // Tie order across lanes, groups and the tail. Include exact zeros,
    // cancellation, zero * nonzero and nonzero products rounded to zero.
    const double values[] = {0., -0., 1., -1., .25, -.5, 0x1p-600, -0x1p-600};
    for (int trial = 0; trial < 200; ++trial) {
      for (size_t i = 0; i < n; ++i) {
        auto endpoints = [&](Vector &v) {
          double l = values[rng() % 8], h = values[rng() % 8];
          if (l > h) swap(l, h);
          v->lo[i] = l; v->hi[i] = h;
        };
        endpoints(x); endpoints(y);
      }
      a.lo = trial % 5 == 0 ? NAN : -10.;
      b.lo = trial % 7 == 0 ? NAN : -0.; b.hi = 0.;
      for (int op = 0; op < 4; ++op) { run(op); run(op, true); }
    }
  }
}

// Eight limbs per profile, mixing near-limit and smaller moduli including
// a 32-bit modulus in a 64-bit row. All support every tested degree.
template<class T> void rns(size_t n, bool bench) {
  vector<uint64_t> primes = sizeof(T) == 4 ? vector<uint64_t>{
      4294828033, 4294729729, 4294483969, 4294475777, 4294451201, 4294008833, 65537, 998244353}
    : vector<uint64_t>{1152921504606830593, 1152921504606748673, 1152921504606683137,
                       1152921504606601217, 281474976768001, 4294991873,
                       4294828033, 65537};
  HefraRnsContext *ctx = nullptr;
  assert(!hefra_rns_create(n, primes.size(), primes.data(), sizeof(T) == 4 ? HEFRA_FORMAT_CANONICAL_U32_LE
                                                                           : HEFRA_FORMAT_CANONICAL_U64_LE, &ctx));
  vector<T> out(n * primes.size()), back(out.size()), row(out.size());
  vector<int64_t> coeff(n), signedOut(n);
  vector<double> re(n/2), im(n/2);
  mt19937_64 rng(41);
  for (auto &c : coeff) c = int64_t(rng());
  coeff[0] = INT64_MIN; coeff[1] = INT64_MAX;
  if (n >= 8) { coeff[2] = 0; coeff[3] = -1; coeff[4] = primes[0]; coeff[5] = -int64_t(primes[0]); }
  for (auto &x : re) x = uniform_real_distribution<double>(-1., 1.)(rng);
  for (auto &x : im) x = uniform_real_distribution<double>(-1., 1.)(rng);
  HefraRnsCall call{};
  call.abi_version = HEFRA_DISPATCH_ABI_VERSION; call.struct_size = sizeof(call); call.scale = 0x1p54;
  if (bench) {
    for (auto op : {HEFRA_RNS_ONLINE_ENCODE, HEFRA_RNS_COEFF_TO_NTT}) {
      for (unsigned jobs : {1u, 4u}) {
        vector<vector<T>> outputs(jobs, out);
        auto worker = [&](unsigned j) {
          auto c = call; c.op = op; c.out = outputs[j].data();
          if (op == HEFRA_RNS_ONLINE_ENCODE) { c.a = re.data(); c.b = im.data(); }
          else c.a = coeff.data();
          for (unsigned i = j; i < 32; i += jobs) assert(!hefra_rns_cpu(ctx, &c));
        };
        string label = op == HEFRA_RNS_ONLINE_ENCODE ? "ONLINE_ENCODE" : "COEFF_TO_NTT";
        measure(label + "_u" + to_string(8*sizeof(T)) + "_J" + to_string(jobs), [&] {
          vector<thread> threads;
          for (unsigned j = 1; j < jobs; ++j) threads.emplace_back(worker, j);
          worker(0);
          for (auto &t : threads) t.join();
        });
        for (auto &v : outputs) assert(v == outputs[0]);
        emit(outputs[0]);
      }
    }
  } else {
    auto check = [&](unsigned op, const void *a, T *dest) {
      call.op = op; call.a = a; call.out = dest;
      assert(!hefra_rns_cpu(ctx, &call));
      for (size_t k = 0; k < row.size(); ++k) assert(dest[k] < primes[k/n]);
    };
    for (size_t i = 0; i < row.size(); ++i) {
      auto q = primes[i/n];
      row[i] = i % 5 == 0 ? q-1 : i % 7 == 0 ? 0 : rng() % q;
    }
    check(HEFRA_RNS_NTT, row.data(), out.data()); emit(out);
    check(HEFRA_RNS_INTT, out.data(), back.data()); assert(back == row);
    check(HEFRA_RNS_INTT, row.data(), back.data()); emit(back);
    check(HEFRA_RNS_COEFF_TO_NTT, coeff.data(), out.data()); emit(out);
    check(HEFRA_RNS_INTT, out.data(), back.data());
    for (size_t k = 0; k < back.size(); ++k) {
      int64_t q = primes[k/n], r = coeff[k%n] % q;
      assert(back[k] == uint64_t(r < 0 ? r + q : r));
    }
    for (int i = 0; i < 4; ++i) {
      if (i == 2) { fill(re.begin(), re.end(), -.5); call.scale = 1.; }
      if (i == 3) { fill(re.begin(), re.end(), -1.); call.scale = 0x1p63; }
      call.b = i == 0 ? im.data() : nullptr; call.out1 = signedOut.data();
      check(HEFRA_RNS_ONLINE_ENCODE, re.data(), out.data()); emit(signedOut); emit(out);
      call.b = call.out1 = nullptr;
      check(HEFRA_RNS_COEFF_TO_NTT, signedOut.data(), back.data()); assert(out == back);
    }
  }
  hefra_rns_destroy(ctx);
}

int main(int argc, char **argv) {
  assert(argc == 2);
  string cmd = argv[1];
  fprintf(stderr, "features %d%d\n", int(CpuFeatures::hasShaNi()), int(CpuFeatures::hasAvx2()));
  if (cmd == "sha") sha();
  if (cmd == "long") {
    // LLVM 23's 32-bit bit-count boundary, with bounded memory.
    vector<uint8_t> block(1 << 20, 42);
    Sha256Simd stream;
    for (int i = 0; i < 512; ++i) stream.update(block);
    emit(stream.final());
  }
  if (cmd == "numeric") numeric(false);
  if (cmd == "rns") for (size_t n : {2, 4, 8, 16, 64, 512, 4096}) { rns<uint32_t>(n, false); rns<uint64_t>(n, false); }
  if (cmd == "bench") {
    vector<uint8_t> block(64 << 20, 0x5a);
    Sha256Simd::Digest digest;
    measure("SHA256", [&] { digest = Sha256Simd::hash(block); });
    emit(digest);
    numeric(true);
    rns<uint32_t>(4096, true); rns<uint64_t>(4096, true);
  }
}
'''


@pytest.fixture(scope='module')
def probe(tmp_path_factory):
    from hefra import mlir
    libs = Path(mlir._registration.__file__).parent
    build = next(p for p in libs.parents if (p/'libhefraCompiler.a').is_file())
    version = tomllib.loads((ROOT/'deps.lock').read_text())['llvm']['version']
    llvm = ROOT/'build/llvm'
    exe = tmp_path_factory.mktemp('simd')/'probe'
    subprocess.run(['c++', '-std=c++17', '-O2', '-fno-rtti', '-ffp-contract=off', '-pthread',
                    '-I', ROOT/'src/Compiler', '-I', ROOT/'runtime/include', '-I', llvm/'include',
                    '-I', ROOT/'.deps'/f'llvm-project-{version}'/'llvm/include', '-x', 'c++', '-', '-x', 'none',
                    build/'libhefraCompiler.a', llvm/'lib/libLLVMSupport.a', llvm/'lib/libLLVMDemangle.a',
                    '-L', libs, f'-Wl,-rpath,{libs}', '-lhefra_runtime', '-o', exe],
                   input=_PROBE, text=True, check=True)
    return exe


def _run(exe, command, mode, data=b'', *, nehalem=False):
    prefix = ['qemu-x86_64', '-cpu', 'Nehalem'] if nehalem else []
    result = subprocess.run([*prefix, exe, command], input=data, capture_output=True, check=True,
                            env=dict(os.environ, HEFRA_CPU_SIMD=mode))
    stats = dict(line.split() for line in result.stderr.decode().splitlines())
    flags = stats.pop('features')
    if mode in ('off', '0') or nehalem:
        assert flags == '00'
    else:
        print(f'SHA-NI={flags[0]} AVX2={flags[1]}')
    assert result.stdout
    return result.stdout, {name: float(value) for name, value in stats.items()}


def test_sha_stream_unaligned_and_nist(probe):
    data = random.Random(42).randbytes(16 << 20)
    cases = [b'abc', b'abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq', b'a'*1_000_000,
             *(data[:n] for n in range(129)), data]
    wire = b''.join(struct.pack('=I', len(x)) + x for x in cases)
    expected = b''.join(sha256(x).digest()*2 for x in cases)
    for mode in ('off', '0', 'auto'):
        assert _run(probe, 'sha', mode, wire)[0] == expected


def test_sha_long_stream(probe):
    expected = sha256()
    block = b'*'*(1 << 20)
    for _ in range(512):
        expected.update(block)
    for mode in ('off', 'auto'):
        assert _run(probe, 'long', mode)[0] == expected.digest()


@pytest.mark.parametrize('command', ['numeric', 'rns'])
def test_raw_bytes(probe, command):
    expected = _run(probe, command, 'off')[0]
    assert expected == _run(probe, command, '0')[0] == _run(probe, command, 'auto')[0]


@pytest.mark.skipif(platform.machine() != 'x86_64' or not shutil.which('qemu-x86_64'),
                    reason='optional old CPU execution check')
def test_no_avx_or_sha(probe):
    for cmd in ('sha', 'numeric', 'rns'):
        data = struct.pack('=I', 3) + b'abc' if cmd == 'sha' else b''
        assert _run(probe, cmd, 'auto', data, nehalem=True)[0] == _run(probe, cmd, 'off', data)[0]


def test_kernel_medians(probe):
    baseline, scalar = _run(probe, 'bench', 'off')
    actual, auto = _run(probe, 'bench', 'auto')
    assert actual == baseline and baseline[:32] == sha256(b'Z'*(64 << 20)).digest()
    mb = (64 << 20)/1e6
    print(f"SHA256 MB/s: {mb/scalar['SHA256']:.1f} -> {mb/auto['SHA256']:.1f}")
    for name, seconds in scalar.items():
        print(f'{name} off={seconds*1e3:.3f}ms auto={auto[name]*1e3:.3f}ms {seconds/auto[name]:.2f}x')


_SIGNED = '''
from pathlib import Path
import sys
from test_region_c2s_lowering import build_signed
from test_region_c2s_exec import _ids
from test_stage2_cuda import TARGET
from test_stage2_multigpu import _verify
from test_m0_golden import U32
from hefra.stage2 import compile_stage2_cuda
root = Path(sys.argv[1])
a = build_signed(root, layers=3)
assert a.module.operation.verify()
(root/'digest').write_text(a.root_digest)
bundle = compile_stage2_cuda(a, root/'model.hefra', hw_query=TARGET[80], allow_research=True,
                             evk_content_ids=_ids, param_store_dir=root/'params', cache_dir=root/'cache',
                             encode_route='coeff', pack_slabs=True, async_queues=True,
                             residue_format=U32, fuse_pointwise_nvptx=False)
_verify(bundle.read_bytes(), U32)
'''


@pytest.mark.skipif(not shutil.which(os.getenv('HEFRA_NVCC', 'nvcc')), reason='requires offline nvcc')
def test_signed512_d3_sm80(tmp_path):
    roots = []
    for mode in ('off', 'auto'):
        root = tmp_path/mode
        root.mkdir()
        env = dict(os.environ, HEFRA_CPU_SIMD=mode, HEFRA_COMPILER_BACKEND='native', HEFRA_JOBS='4',
                   CUDA_VISIBLE_DEVICES='', PYTHONPATH=os.pathsep.join(map(str, (ROOT, ROOT/'tests'))))
        subprocess.run([sys.executable, '-c', _SIGNED, root], check=True, env=env, cwd=ROOT)
        roots.append(root)
    a, b = roots
    assert (a/'digest').read_bytes() == (b/'digest').read_bytes()
    left, right = (next(root.glob('signed512-*')) for root in roots)
    for x, y in [(left, right), (a/'params', b/'params')]:
        paths = {p.relative_to(x) for p in x.rglob('*') if p.is_file()}
        assert paths and paths == {p.relative_to(y) for p in y.rglob('*') if p.is_file()}
        for path in paths:
            assert (x/path).read_bytes() == (y/path).read_bytes(), path
    x, y = ((root/'model.hefra').read_bytes() for root in roots)
    assert x == y and sha256(x).digest() == sha256(y).digest()
    print('SIGNED512 D3 root:', (a/'digest').read_text(), 'SM80 SHA-256:', sha256(x).hexdigest())
