"""Standalone native PassManager tests; no native import at collection time."""
import argparse
from io import BytesIO


TYPES = '''
!p = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[7,3]>, domain=ntt>
!rev = !rns.poly<ctx=@ctx, basis=#rns.basis<ids=[3,7]>, domain=ntt>
'''
MUL = '%p = rns.poly_mul %a, %b : (!p,!p) -> !p\n'
ADD = '%out = rns.poly_add %p, %c : (!p,!p) -> !p\n'
PAIR = MUL + '''
  %q = rns.poly_mul %c, %a : (!p,!p) -> !p
  %s = rns.poly_add %p, %q : (!p,!p) -> !p
'''


def function(body, name='@host'):
    return f'''func.func {name}(%a: !p, %b: !p, %c: !p) -> !p {{
      {body}
      return %out : !p
    }}'''


def bytecode(module):
    buf = BytesIO()
    module.operation.write_bytecode(buf)
    return buf.getvalue()


def check_patterns():
    from hefra.bench.rns_fusion_demo.model import FIRST, PASS
    from hefra.mlir import ir, passmanager

    # The arguments and operations returned by apply borrow storage from their
    # modules. Keep the owners alive for all SSA checks in this context.
    modules = []

    def apply(body, pipeline=PASS, *, extra='', unchanged=False):
        m = ir.Module.parse(TYPES + 'module {\n' + extra + '\n' + function(body) + '\n}')
        assert m.operation.verify()
        before = bytecode(m)
        passmanager.PassManager.parse(f'builtin.module({pipeline})').run(m.operation)
        assert m.operation.verify()
        if unchanged:
            assert bytecode(m) == before, body
        modules.append(m)
        block = m.body.operations[-1].regions[0].blocks[0]
        return tuple(block.arguments), [v.operation for v in block.operations]

    # One legal side, with the addend defined after the product.
    for operands in ('%p, %n', '%n, %p'):
        args, (neg, madd, ret) = apply(MUL + f'''
          %n = rns.poly_neg %c : (!p) -> !p
          %out = rns.poly_add {operands} : (!p,!p) -> !p''')
        a, b, c = args
        assert neg.name == 'rns.poly_neg' and neg.operands[0] == c
        assert madd.name == 'rns.poly_madd' and tuple(madd.operands) == (a, b, neg.result)
        assert ret.operands[0] == madd.result

    # Both legal: the right product wins, and both consumers of the sum move.
    args, (mul, madd, neg, sub, ret) = apply(PAIR + '''
      %n = rns.poly_neg %s : (!p) -> !p
      %out = rns.poly_sub %s, %n : (!p,!p) -> !p''')
    a, b, c = args
    assert mul.name == 'rns.poly_mul' and tuple(mul.operands) == (a, b)
    assert madd.name == 'rns.poly_madd' and tuple(madd.operands) == (c, a, mul.result)
    assert neg.operands[0] == madd.result and tuple(sub.operands) == (madd.result, neg.result)
    assert ret.operands[0] == sub.result

    # The right product is shared or annotated. Only the left may disappear.
    for annotated in (False, True):
        body = PAIR.replace('%c, %a :', '%c, %a {demo.keep} :') if annotated else PAIR
        tail = '%out = rns.poly_sub %s, ' + ('%b' if annotated else '%q') + ' : (!p,!p) -> !p'
        (a, b, c), (mul, madd, sub, _) = apply(body + tail)
        assert mul.name == 'rns.poly_mul' and tuple(mul.operands) == (c, a)
        assert ('demo.keep' in mul.attributes) == annotated
        assert madd.name == 'rns.poly_madd' and tuple(madd.operands) == (a, b, mul.result)
        assert tuple(sub.operands) == (madd.result, b if annotated else mul.result)

    # Skip an ineligible add, then stop after exactly one *legal* site.
    chain = '''
      %n = rns.poly_add %a, %c : (!p,!p) -> !p
      %p = rns.poly_mul %a, %b : (!p,!p) -> !p
      %s = rns.poly_add %n, %p : (!p,!p) -> !p
      %q = rns.poly_mul %s, %c : (!p,!p) -> !p
      %out = rns.poly_add %q, %b : (!p,!p) -> !p'''
    (a, b, c), (n, first, q, out, _) = apply(chain, FIRST)
    assert first.name == 'rns.poly_madd' and tuple(first.operands) == (a, b, n.result)
    assert q.name == 'rns.poly_mul' and tuple(q.operands) == (first.result, c)
    assert out.name == 'rns.poly_add' and tuple(out.operands) == (q.result, b)
    (a, b, c), (n, first, second, ret) = apply(chain)
    assert first.name == second.name == 'rns.poly_madd'
    assert tuple(second.operands) == (first.result, c, b) and ret.operands[0] == second.result

    for body in (
        MUL + ADD.replace('%p, %c', '%p, %p'),
        MUL + '%n = rns.poly_neg %p : (!p) -> !p\n' + ADD.replace('%c', '%n'),
        MUL + '%s = rns.poly_add %p, %a : (!p,!p) -> !p\n' + ADD.replace('%c', '%s'),
        MUL.replace(' :', ' {demo.scale = 1 : i64} :') + ADD,
        MUL + ADD.replace(' :', ' {demo.keep} :'),
        MUL.replace(' :', ' {affinity=#flow.device_affinity<@cpu0,[0]>} :')
        + ADD.replace(' :', ' {flow.affinity=#flow.device_affinity<@cpu0,[1]>} :'),
        MUL + '''
          %r = rns.drop_limbs %p {target_basis=#rns.basis<ids=[3,7]>} : (!p) -> !rev
          %s = rns.drop_limbs %r {target_basis=#rns.basis<ids=[7,3]>} : (!rev) -> !p
        ''' + ADD.replace('%p', '%s'),
    ):
        apply(body, unchanged=True)

    # A private symbol at module depth is not the host. A public executable
    # entry isn't either. Also prohibit sinking across a call or dispatch.
    helper = function(MUL + ADD, 'private @helper')
    device = 'flow.executable @device { flow.executable_export @entry\n' + function(MUL + ADD, '@entry') + '\n}'
    for pipeline in (PASS, FIRST):
        apply(ADD.replace('%p', '%a'), pipeline, extra=helper + '\n' + device, unchanged=True)
        apply(MUL + ADD, pipeline, extra=function(MUL + ADD, '@other'), unchanged=True)
        apply(MUL + 'func.call @barrier() : () -> ()\n' + ADD, pipeline,
              extra='func.func private @barrier() { return }', unchanged=True)
        apply('''
          %one = arith.constant 1 : index
          %zero = arith.constant 0 : index
        ''' + MUL + '''
          "flow.dispatch"(%one, %one, %one, %one, %one, %one, %zero)
            {callee=@device::@entry, affinity=#flow.device_affinity<@cpu0,[0]>}
            : (index,index,index,index,index,index,index) -> ()
        ''' + ADD, pipeline, extra='''flow.executable @device {
          flow.executable_export @entry
          func.func @entry() { return }
        }''', unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--allow-research', required=True, action='store_true')
    parser.parse_args()
    if not __debug__:
        raise RuntimeError('pattern checks require assertions; do not use -O')
    from hefra.bench.rns_fusion_demo import register_passes
    from hefra.mlir import create_context
    register_passes()
    with create_context():
        check_patterns()
    print('PASS: right preference, fallback, first, ownership and host boundaries')


if __name__ == '__main__':
    main()
