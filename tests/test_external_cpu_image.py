"""Static provider-image compatibility checks; auditing must not run DSO constructors."""
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import pytest

from hefra.stage2._native_cpu_image import audit_cpu_image


_MACHINE = platform.machine()
pytestmark = pytest.mark.skipif(sys.platform != 'linux' or _MACHINE not in ('x86_64', 'aarch64') or
                                not shutil.which('cc') or not shutil.which('readelf'), reason='Linux ELF toolchain')
_QUERY = 'hefra_cpu_executable_query_v1'


def _build(path, body, flags=('-shared', '-fPIC')):
    subprocess.run(['cc', '-x', 'c', '-', *flags, '-o', path], input=body.encode(), check=True)
    return path.read_bytes()


def test_offline_cpu_audit_never_loads_the_image(tmp_path):
    marker = tmp_path/'ctor-ran'
    image = _build(tmp_path/'valid.so', f'''#include <stdio.h>
__attribute__((constructor)) static void ctor(void) {{ fclose(fopen("{marker}", "w")); }}
void *{_QUERY}(void) {{return 0;}}''')
    audit_cpu_image(image, _MACHINE)
    assert not marker.exists()
    with pytest.raises(ValueError, match='ELF64'):
        audit_cpu_image(image, 'aarch64' if _MACHINE == 'x86_64' else 'x86_64')
    with pytest.raises(ValueError):
        audit_cpu_image(image[:100], _MACHINE)


@pytest.mark.parametrize('body,flags', [
    (f'int {_QUERY};', ['-shared', '-fPIC']),
    (f'extern int {_QUERY}(void); int run(void) {{return {_QUERY}();}}', ['-shared', '-fPIC']),
    (f'int {_QUERY}(void) {{return 0;}}', ['-shared', '-fPIC', '-fvisibility=hidden']),
    (f'int {_QUERY}(void) {{return 0;}}', ['-shared', '-fPIC', '-Wl,-rpath,/tmp/author']),
    (f'int {_QUERY}(void) {{return 0;}} int main(void) {{ return 0; }}', ['-fPIE', '-pie', '-rdynamic']),
    (f'int {_QUERY}(void) {{return 0;}}', ['-c']),
])
def test_invalid_cpu_images(tmp_path, body, flags):
    with pytest.raises(ValueError):
        audit_cpu_image(_build(tmp_path/'invalid', body, flags), _MACHINE)


def test_private_dependency_is_not_deployable(tmp_path):
    _build(tmp_path/'libauthor.so', 'int author(void) {return 0;}')
    image = _build(tmp_path/'kernel.so', f'extern int author(void); int {_QUERY}(void) {{return author();}}',
                   ['-shared', '-fPIC', '-L', tmp_path, '-lauthor'])
    with pytest.raises(ValueError, match='libauthor.so'):
        audit_cpu_image(image, _MACHINE)
