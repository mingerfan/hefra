"""S0 tracing: each Python arithmetic operator immediately creates a native op."""

from ..mlir import dialect_module


class Ciphertext:
    """An SSA value in the current MLIR insertion point, not a deferred graph."""

    __slots__ = ('value',)

    def __init__(self, value):
        self.value = value

    def __neg__(self):
        return Ciphertext(dialect_module('fhe').neg(self.value.type, self.value))

    def __add__(self, other):
        return Ciphertext(dialect_module('fhe').add(self.value.type, self.value, other.value))

    def __bool__(self):
        raise TypeError('ciphertexts have no Python truth value')
