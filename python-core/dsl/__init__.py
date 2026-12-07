"""FHE tracing front ends. The reference tracer is not loaded on the native path."""

__all__ = ["fhe", "fhe_func", "FheFunction", "Ciphertext", "Plaintext", "host", "host_pipeline", "HostPipeline"]


def __getattr__(name):
    if name in __all__:
        from . import _reference
        return getattr(_reference, name)
    raise AttributeError(name)
