"""Which ``extra_passes`` keep Stage 1's numerical verdict. No MLIR import: planners use this too.

Stage 2 checks the interface and the structure of a rewritten program, not its
arithmetic. Only upstream cleanups that hefra relies on itself are trusted to
preserve the values; every other pipeline is an author rewrite, i.e. research.
"""
import re

EQUIVALENT_PASSES = frozenset({'cse', 'canonicalize'})
_MODULE = re.compile(r'\s*builtin\.module\((.*)\)\s*', re.S)


def research_passes(pipelines):
    """The pipelines, in order, that are not plain lists of trusted passes.

    Deliberately strict: options, nesting under another op and anything that
    does not parse as names count as an author rewrite.
    """
    def trusted(text):
        inner = _MODULE.fullmatch(text)
        names = (inner[1] if inner else text).split(',')
        return all(name.strip() in EQUIVALENT_PASSES for name in names)
    return tuple(p for p in pipelines if not trusted(p))
