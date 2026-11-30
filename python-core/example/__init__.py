"""Auto-discovered example-scoped Hefra extensions (from examples/)."""

from ..build import extension_package_dir

__path__ = [str(extension_package_dir("example"))]
