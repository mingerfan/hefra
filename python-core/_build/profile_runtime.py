"""Incremental standalone CUDA Runtime for the editable `hefra profile` launcher."""

import ctypes as ct
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tomllib

from .build import ROOT, command
from .dependencies import build_lock


def visible_sms() -> list[int]:
    """Use CUDA's logical device order; do not probe physical cards via nvidia-smi."""
    driver = ct.CDLL('libcuda.so.1')

    def call(name, *args):
        code = getattr(driver, name)(*args)
        if code:
            raise RuntimeError(f'{name}: CUDA error {code}; check device visibility or specify --sm')

    call('cuInit', 0)
    count, device, major, minor = (ct.c_int() for _ in range(4))
    call('cuDeviceGetCount', ct.byref(count))
    sms = set()
    for i in range(count.value):
        call('cuDeviceGet', ct.byref(device), i)
        call('cuDeviceGetAttribute', ct.byref(major), 75, device)
        call('cuDeviceGetAttribute', ct.byref(minor), 76, device)
        sms.add(10 * major.value + minor.value)
    if not sms:
        raise ValueError('no visible CUDA devices; check CUDA_VISIBLE_DEVICES or specify --sm')
    return sorted(sms)


def target_sms(target: str | None) -> list[int]:
    if target and Path(target).suffix == '.toml':
        with Path(target).open('rb') as f:
            devices = tomllib.load(f).get('devices', [])
        sms = {int(m[1]) for d in devices if isinstance(d, dict) and d.get('backend') == 'cuda'
               for t in d.get('exec_targets', []) if (m := re.fullmatch(r'cuda-sm(\d{2,3})', str(t)))}
        if sms:
            return sorted(sms)
    return visible_sms()


def build_runtime(target: str | None, sm: int | None, cupti: bool) -> tuple[Path, Path]:
    """Build only hefra_runtime, even on a node with no LLVM/MLIR checkout."""
    sms = [sm] if sm is not None else target_sms(target)
    toolkit = os.environ.get('CUDAToolkit_ROOT') or os.environ.get('CUDA_HOME')
    nvcc = os.environ.get('CUDACXX') or (str(Path(toolkit) / 'bin/nvcc') if toolkit else 'nvcc')
    compiler = shutil.which(nvcc)
    if not compiler or not shutil.which('cmake'):
        raise ValueError('CUDA profiling needs CMake and nvcc, or --runtime-lib / HEFRA_RUNTIME_LIB')
    compiler = str(Path(compiler).resolve())
    version = subprocess.check_output([compiler, '--version'], text=True)
    jobs = int(os.environ.get('HEFRA_JOBS', '2'))
    if jobs < 1:
        raise ValueError('HEFRA_JOBS must be positive')
    settings = tuple(os.getenv(key) for key in ('CC', 'CXX', 'CUDAHOSTCXX', 'CUDAFLAGS', 'CXXFLAGS', 'CUDAToolkit_ROOT'))
    key = hashlib.sha256(repr((compiler, version, settings, cupti)).encode()).hexdigest()[:12]
    directory = ROOT / 'build/profiler' / ('cuda-sm' + '-'.join(map(str, sms)) + '-' + key)
    directory.mkdir(parents=True, exist_ok=True)
    with build_lock(directory):
        command('Configuring standalone profiling Runtime', [
            'cmake', '-S', str(ROOT / 'runtime'), '-B', str(directory),
            '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_TESTING=OFF', '-DHEFRA_ENABLE_PROFILER=ON',
            '-DHEFRA_ENABLE_CUDA=ON', f'-DHEFRA_ENABLE_CUPTI={"ON" if cupti else "OFF"}',
            f'-DCMAKE_CUDA_COMPILER={compiler}', '-DCMAKE_CUDA_ARCHITECTURES=' + ';'.join(map(str, sms)),
        ])
        command('Building standalone profiling Runtime', [
            'cmake', '--build', str(directory), '--target', 'hefra_runtime', '--parallel', str(jobs),
        ])
    return (directory / 'libhefra_runtime.so').resolve(strict=True), Path(compiler).parent.parent
