from hefra.extension_spec import ExtensionSpec

# The serving library and key preparation tool are built by the author, not MLIR.
EXTENSION = ExtensionSpec(sources=(), python_sources=('ops.py',))
