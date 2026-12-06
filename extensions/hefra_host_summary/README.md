# Hefra host summary

A packaged L1 extension for the v0 host-function-only wheel gate. It registers
no passes or CUDA kernels. After installing the wheel, register it from outside
the source tree:

```python
from hefra.ext.hefra_host_summary import register_ext_funcs

register_ext_funcs()
```

`ext_hefra_host_summary_l2_stats` is a synchronous VM import with no integer
arguments or results. It reads one borrowed rank-1 `HEFRA_REF_HOST_VIEW` of
`HEFRA_DTYPE_F64` and returns a new writable f64 host view of shape `[3]`,
transferring its `+1` reference. For input `[1.5, -2.0, 0.5]`, expect
`[3.0, 0.0, 2.0]` (`[count, sum, max_abs]`). An empty vector returns three
zeros. NaNs propagate to the sum and are ignored by `max_abs`.

A malformed call or input view returns `HEFRA_STATUS_INVALID_ARGUMENT`; a
failed allocation returns `HEFRA_STATUS_OUT_OF_MEMORY`. Neither failure
writes the result slot.
