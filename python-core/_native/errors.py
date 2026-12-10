"""Errors shared between editable builds and the installed runtime."""


class BuildError(RuntimeError):
    pass


class UnsupportedComponentError(ValueError):
    pass


class UnsupportedExtensionError(ValueError):
    pass
