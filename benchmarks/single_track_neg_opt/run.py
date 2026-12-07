"""Correctness smoke test for the native L2 pass (no timing)."""

from hefra.bench import single_track_neg_opt
from hefra.mlir import create_context, ir, passmanager


MODULE = """
!a = !fhe.ct<ctx=@ctx, keyset=@ks, level=1, ncomp=2, scale=1.0:f64>
!b = !fhe.ct<ctx=@ctx, keyset=@ks, level=1, ncomp=3, scale=1.0:f64>
module {
  func.func @example(%a: !a, %b: !b) -> (!b, !b) {
    %na = fhe.neg %a : (!a) -> !a
    %nna = fhe.neg %na : (!a) -> !a
    %nb = fhe.neg %b : (!b) -> !b
    %sum = fhe.add %nna, %nb : (!a, !b) -> !b
    return %sum, %nb : !b, !b
  }
}
"""


def main():
    single_track_neg_opt.register_passes()
    with create_context():
        module = ir.Module.parse(MODULE)
        pm = passmanager.PassManager.parse("builtin.module(bench-single-track-neg-opt-fold)")
        pm.run(module.operation)
        module.operation.verify()
        block = module.body.operations[0].regions[0].blocks[0]
        neg, sub, ret = block.operations
        assert [op.operation.name for op in (neg, sub, ret)] == ["fhe.neg", "fhe.sub", "func.return"]
        assert list(sub.operands) == list(block.arguments)
        assert neg.operands[0] == block.arguments[1]
        assert list(ret.operands) == [sub.results[0], neg.results[0]]
        print(module)


if __name__ == "__main__":
    main()
