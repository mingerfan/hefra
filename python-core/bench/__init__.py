"""Auto-discovered benchmark-scoped Hefra extensions (from benchmarks/)."""

from ..build import extension_package_dir

__path__ = [str(extension_package_dir("bench"))]
