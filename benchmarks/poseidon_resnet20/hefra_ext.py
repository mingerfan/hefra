from hefra.extension_spec import ExtensionSpec

# The C++ runner is a separate trusted application, not an MLIR plugin.
EXTENSION = ExtensionSpec(sources=(), python_sources=('run.py',))
