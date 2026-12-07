# Bootstrap math and admission contract

**Ports.** In `R=Z[X]/(X^N+1)`, `N` a power of two, let `B_l=(q0,…,q_l)`, `Q_l=∏B_l`. The logical level is the number of remaining drops, not a bit count. `B_boot=B_L` is in the *same* context, disjoint from the auxiliary `P`. Input: a two-component NTT CT at `B_0` and scale `Δ`. Assume a valid low-noise encoding with coefficient phase `m` (including its existing RLWE error), `|m_j|<q0/2`. All arithmetic below the slot abstraction is modular; there is no extraction of `m` or the secret `s` by the evaluator.

### 1. ModRaise is not decryption, ModUp of a KS digit, or a scale conversion

For each component separately, INTT, then apply `rns.mod_raise : poly<B_0,coeff> → poly<B_boot,coeff>`, then NTT. For a source basis `B` with odd product `D`, coefficient residues `a_p`, define

```
v = (Σ_{p∈B} a_p (D/p) ((D/p)^(-1) mod p)) mod D   # 0 ≤ v < D
u = v if 2v < D else v-D
out[q] = u mod q                                     # canonical 0,…,q-1
```

The toy op admits **only** `B=B_0=(q0)` and the strict ordered top working basis. Signed lift is per coefficient, not per NTT sample. The old limbs survive exactly. Scale bits do not change. Over the integers in `R`, `lift(c0)+lift(c1)s = m + q0 I`; hence the same identity holds modulo `Q_L`. `I` is a generally nonzero vector of carries. Merely extending the basis does **not** refresh the message.

### 2. CoeffsToSlots: extract real coefficient channels

Let `S=N/2`, `a` be the declared live slot count, `p=next_power_of_two(a)` and `d=S/p`. For periodic packing require `p=a`. Roots are in v0 pow5 order: slot `r` evaluates at `exp(πi·5^r/N)`. A rotation `R_k z[j]=z[j+k mod S]` is switch-first. Sum rotations of the raised ciphertext at offsets `p,2p,…,S/2` by the doubling trace `z ← z + R_k z`. This sums the subgroup fixing `X^d`: it annihilates all monomials except `X^(d j)`, multiplying retained coefficients by `d`. Crucially, the trace acts on the **raised phase**, not just on an assumed repeating ciphertext. Individual RLWE components need not be sparse.

Write `f=lift(c0)+lift(c1)s`, `A_j=f_(dj)`, `B_j=f_(d(j+p))`, `0≤j<p`. Ignoring CKKS errors in the *operations*, the resulting repeated block is `(d/Δ) E(A+iB)` where

```
E[r,j] = exp(2πi · ((5^r · j) mod 4p)/(4p)),     E* E = p Id.
```

This follows because a `5^r`-root sends `(X^d)^p` to `i` and the powers `5^r mod 4p` enumerate the odd exponents equal to 1 modulo 4. Thus the matrix `M=(Δ/(2dpq0)) E*`, followed by `z + conjugate(z)`, gives `A/q0`. Use `-iM` for `B/q0`. We must reduce both real channels (even for real user slots).

For any such matrix let `D_k[j]=M[j,j+k mod p]`. With `b=ceil(sqrt(p))`, group `k=g+j`, `g` a multiple of `b`, `0≤j<b`, `g+j<p`:

```
Mx = Σ_g R_g (Σ_j (R_-g D_(g+j)) ⊙ R_j x).
```

Diagonals are public PTs, periodically extended to `S` slots. A term is `encode → mul_plain → rescale_next`. Baby rotations can be reused; partial sums and giants stay on one output level. No row is applied host-side to secret values.

### 3. EvalMod: a local approximation, not a global sawtooth

Each retained slot now contains `t=I_j+u`, `u=m_j/q0`. Reduce to `u` **near integers** using `sin(2πt)/(2π)`, not `cos(2πt)/(2π)` (wrong parity). The exact periodic approximation has error at most `(2π)^2 |u|^3/6`. It is not a uniformly accurate approximation across half-integers. `Δ ≤ q0/16` gives message headroom for bounded test inputs; pre-existing noise and errors in C2S must also be small. A noisy or already wrapped input cannot be recovered on demand.

For the prototype choose `r=ceil(log2(2π(N/2+1.25)))`, `k=round(2^r/6)` and `z=(2π/2^r)(t+k-1/4)`. The integer offset puts small carries near angle `π/3` rather than the poorly conditioned endpoint of a large Chebyshev polynomial. Since `|t|≤(1+||s||_1)/2` for the ideal centered component lifts, `|z|≤2.25`. Start with the degree-16 cosine series truncated in the Chebyshev basis (`b=2.25`):

```
y0 = J0(b) + 2 Σ_{j=1}^8 (-1)^j J_(2j)(b) T_(2j)(z/b)
y_(j+1) = 2 y_j^2 - 1                        # r times; square, relin, rescale
result = y_r / (2π)
```

In exact arithmetic starting at `cos(z)`, `y_r = cos(2^r z) = sin(2πt)`. The series truncation error before rounding is bounded by `2 Σ_{j≥9} |J_(2j)(b)|` (below `4e-15`); stored binary64 coefficients in powers of `z²`, Horner arithmetic, quantized PTs, rescaling and KS add error. Doubling is *not* error-neutral: if `|e|≤ε` and the exact cosine has magnitude ≤1, the next error is ≤`4ε+2ε²` plus that step's HE error. An interval argument tighter than this pessimistic recurrence is needed for a production certificate.

### 4. SlotsToCoeffs and budget

Apply `E` to the cleaned real and imaginary channels with gains `q0/Δ` and `i q0/Δ`, and add. Periodic input is restored in all `d` blocks. For ordinary compact zero-fill, the normalized trace averaged **one live block** with `d-1` zero blocks. Multiply the gains by `d` and fuse a mask `row<a` into each output diagonal **before** its BSGS pre-rotation, in physical slot order. This restores the original live slots and zero padding; it also amplifies approximation errors by `d`. Declaring fewer slots than actually used loses information.

Work scale `W` is the top drop prime. Every weighted product uses `pt_scale=RN64(q_l W/scale_in)`, forward multiplies and divides via normal v0 rescale; CT products have `scale_xy=RN64(scale_x scale_y)` and relinearize before rescaling. Additions require bit-identical scales. No component is divided by a non-integer outside an RNS rescale, and there is no arbitrary metadata retag. For our Horner schedule the serial cost is **`1 + (11+r) + 1 = 13+r` drops** (C2S; angle, square, leading PT product, seven CT Horner products, `r` doubles, normalization; S2C). Thus `L ≥ 13+r+k_out` for `k_out>0`. Example: `N=1024`, `r=12`, `L=27`, 50-bit `q0`, ~45-bit drops, two ~55-bit special primes, `Δ=2^45`. The toy returns at level 2. The output scale is the computed scale near `W`, not necessarily `Δ` bit-for-bit.

For a ternary secret of Hamming weight `h`, `|I_j|≤(h+1)/2+|m_j|/q0`; sparse keys admit a smaller certified `r` (roughly `log2 h`), saving ~one drop prime per bit of range reduction. Dense keys have `h≤N`; a typical-case `O(sqrt(h))` carry is **not** a worst-case bound. The implementation always budgets for dense ternary keys. A distributional cutoff requires a failure probability and union bound over coefficients and repeated bootstraps. Independently of EvalMod accuracy, the **union** of working and special primes counts towards the RLWE security bound; neither a sparse key nor these huge toy moduli inherit a 128-bit claim.

### 5. Decomposition contract

* **Pass 1.1:** require a caller-supplied, built-in `BootstrapProfile` with validated packing, input scale, fixed single-prime catalog, `test-only-ternary`, and feasible `target_level`. Emit the explicit circuit above (final subset `mod_drop` if requested). No source `verified=true`, callback, opaque import, SK, host refresh, or user-authored `fhe.mod_raise` is authorization.
* **Pass 1.2 / Gate 1A:** bind the actual frozen input `(ctx,keyset,level=0,ncomp=2,scale_bits)` and replay ordinary typing, encodes, EVK directions and steady-scale checks. Match each site's sub-DAG, constant digests, operands, primitive attributes and output type to the built-in recipe, reject standalone raises and escaping intermediates. No bootstrap remains. Part B explicitly reports **Unknown**: v0's slot interval analysis does not prove the encrypted carries or the final approximation. Keep structural admission separate from a proof of precision.
* **Pass 1.3 / Gate 1B:** expand into v0 mathematical RNS ops plus the unary `rns.mod_raise`; no `rns.opaque_call`. Complex diagonal literals are compact interleaved LE binary64 real/imag pairs, content-addressed like v0 real weights. Verify ordered bases, domains, manifests and port scales on disk reload. EVKs have the original v0 digit IDs. See [lowering](02-lowering-and-multigpu.md).
