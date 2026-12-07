"""Hardware-independent CKKS compilation and exact RNS artifact execution."""

__all__ = ['CryptoContext', 'Evaluator', 'NumericWarning', 'PrimeCatalog', 'Profile', 'Stage1Error',
           'compile_stage1', 'evaluate_artifact', 'scale_bits', 'scale_from_bits', 'verify_rns_artifact']

_PASSES = frozenset({'CryptoContext', 'NumericWarning', 'PrimeCatalog', 'Profile', 'Stage1Error',
                     'compile_stage1', 'scale_bits', 'scale_from_bits', 'verify_rns_artifact'})
_EVAL = frozenset({'Evaluator', 'evaluate_artifact'})


def __getattr__(name):
    if name in _PASSES:
        from . import passes
        return getattr(passes, name)
    if name in _EVAL:
        from . import evaluator
        return getattr(evaluator, name)
    raise AttributeError(name)
