"""Trace FHE programs directly into registered native MLIR."""

__all__ = ["fhe", "fhe_func", "FheFunction", "Ciphertext", "Plaintext", "host", "host_pipeline", "HostPipeline"]


def __getattr__(name):
    if name in __all__:
        from . import native
        return getattr(native, name)
    raise AttributeError(name)
