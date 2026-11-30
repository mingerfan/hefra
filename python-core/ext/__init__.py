"""Auto-discovered hoisted Hefra extensions (from extensions/)."""

from ..build import extension_package_dir

__path__ = [str(extension_package_dir("ext"))]
