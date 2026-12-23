from hefra.extension_spec import ExtensionSpec

EXTENSION = ExtensionSpec(
    python_sources=('model.py',),
    mlir_targets=('MLIRAsmParser',),
    derived_from='benchmarks/rns_fusion_demo/model.py',
)
