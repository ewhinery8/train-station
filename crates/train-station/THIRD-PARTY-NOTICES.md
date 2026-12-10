# Third-party numerical code

The numerical routines below adapt upstream algorithms, coefficients or exceptional-value
branches. Their upstream notices remain applicable. These are source attributions, not Rust
crate dependencies. Train Station's own code is MIT OR Apache-2.0.

This inventory was checked against the source on 29 November 2026. Versions below identify
the upstream files compared during this audit; the original ports did not consistently record
their upstream download revision. A matching formula alone does not establish historical
authorship. Standard mathematical identities, locally evaluated Taylor series, lane plumbing
and calls to Rust's standard library are not attributed as copied implementations.

**Release disposition:** L2 replaces the previously identified glibc/Moshier complex and
F32 arcsine implementations and the multiplication of unresolved libgcc provenance.
The replacements below use permissive FreeBSD/OpenLibm sources, published mathematical
algorithms, and LLVM compiler-rt's MIT option. Their notices remain applicable alongside
Train Station's MIT OR Apache-2.0 licence.

## Inventory

Our paths below are relative to `src/`. A grouped row includes the named private helpers and
their coefficient tables. Wrappers and derivatives written here inherit a dependency on a
ported value core without becoming additional upstream ports.

Upstream reference roots:

- **OpenLibm 0.8.7:** [src](https://github.com/JuliaMath/openlibm/tree/v0.8.7/src),
  [licences](https://github.com/JuliaMath/openlibm/blob/v0.8.7/LICENSE.md). Its fdlibm lineage
  is Sun fdlibm 5.3, through FreeBSD msun. The individual scalar files below retain Sun's notice.
- **FreeBSD 14.3.0:** [lib/msun/src](https://github.com/freebsd/freebsd-src/tree/release/14.3.0/lib/msun/src).
- **musl 1.1.12:** [expf.c](https://git.musl-libc.org/cgit/musl/tree/src/math/expf.c?h=v1.1.12),
  [versioned mirror](https://github.com/ifduyue/musl/blob/v1.1.12/src/math/expf.c).
  [musl 1.2.5 COPYRIGHT](https://github.com/ifduyue/musl/blob/v1.2.5/COPYRIGHT)
  distinguishes its overall MIT licence from the notices retained by its math files.
- **PyTorch 2.14.0:** [source](https://github.com/pytorch/pytorch/tree/v2.14.0),
  [BSD-3 licence](https://github.com/pytorch/pytorch/blob/v2.14.0/LICENSE).
- **LLVM compiler-rt 7.1.0:** [muldc3.c](https://github.com/llvm/llvm-project/blob/llvmorg-7.1.0/compiler-rt/lib/builtins/muldc3.c),
  [dual licence](https://github.com/llvm/llvm-project/blob/llvmorg-7.1.0/compiler-rt/LICENSE.TXT);
  the MIT option is used here.

| Our file and routine(s) | Upstream file(s) and version | Licence / attribution scope |
|---|---|---|
| `ops/shared/math_trig_f64.rs`: `reduce`, `kernel_sin`, `kernel_cos` | OpenLibm 0.8.7 `src/e_rem_pio2.c`, `k_sin.c`, `k_cos.c` | Sun; split constants and minimax kernels; reduction adapted locally |
| `ops/shared/math_atan.rs`: `atan_lanes`, `atan_reduce`, `atan_poly`, `atan_correct` | OpenLibm 0.8.7 `src/s_atanf.c` | Sun; coefficients, reductions and reconstruction |
| `ops/shared/math_atan.rs`: `atan2_lanes`, `exponent_gap`, `quadrant`, `zero_and_inf` | OpenLibm 0.8.7 `src/e_atan2f.c` | Sun; quadrant, exponent and special-value cases; seeded derivatives are local |
| `ops/shared/math_asin.rs`: `acos_lanes`, `ratio`, `acos_small`, `acos_negative`, `acos_positive` | OpenLibm 0.8.7 `src/e_acosf.c` | Sun; rational coefficients and split-root reconstruction |
| `ops/shared/math_asin.rs`: `asin_lanes` and reconstruction helpers | OpenLibm 0.8.7 `src/e_asinf.c`, `e_asin.c` | Sun; rational approximation and compensated half-angle reconstruction; replaces Moshier expansion |
| `ops/shared/math_erf.rs`: `erf_lanes`, `erf_low`, `erf_mid`, `erf_tail`, `pp`, `qq`, `pa`, `qa`, `ra`, `sa`, `rb`, `sb` | OpenLibm 0.8.7 `src/s_erff.c` | Sun; adapted range structure; the shorter F32 fits here differ from the upstream coefficient tables |
| `ops/shared/math_erf.rs`: `erfc_lanes`, `erfc_low`, `erfc_rational`, `erfc_asymptotic`, `erfc_low_f64`, `erfc_rational_f64`, `erfc_asymptotic_f64`, `ERFC_*` | OpenLibm 0.8.7 `src/s_erff.c`; also musl 1.2.5 `src/math/erff.c` | Sun; F32 coefficients evaluated in F64 here; Taylor exponential helpers and lane maps are local |
| `ops/shared/math_erf_f64.rs`: `erf_f64`, `erfc_f64`, `small_ratio`, `erfc_middle`, `erfc_tail_from`, `erfc_tail`, `erfc_with_tail`, coefficient tables | FreeBSD 14.3.0 `lib/msun/src/s_erf.c` | Sun; rational approximations and split-square tail; half-square and derivative compositions are local extensions |
| `ops/shared/math_inverse_f64.rs`: `rational`, `asin_f64`, `acos_f64`, `atan_f64`, coefficient tables | FreeBSD 14.3.0 `lib/msun/src/e_asin.c`, `e_acos.c`, `s_atan.c` | Sun; fixed-order lane adaptations |
| `ops/shared/math_hyper_f64.rs`: `half_exp`, `sinh_f64`, `cosh_f64`, `tanh_f64`, `asinh_f64`, `acosh_f64`, `atanh_f64` | FreeBSD 14.3.0 `lib/msun/src/e_sinh.c`, `e_cosh.c`, `s_tanh.c`, `s_asinh.c`, `e_acosh.c`, `e_atanh.c` | Sun; range-selected formulas adapted over local exp/log cores, with changed thresholds |
| `ops/shared/math_exp.rs`: `reduce_ln2`, `exp_pade_fraction`, `exp_kernel`, `exp2_hi_lo` | musl 1.1.12 `src/math/expf.c` (from FreeBSD `e_expf.c`) | Sun; split constants and two-coefficient Padé; base-2 pair reconstruction is local |
| `ops/shared/math_exp.rs`: `reduce_ln2_expm1`, `expm1_quotient`, `expm1_primary_e`, `expm1_k1`, `expm1_scaled`, `expm1_lanes` | OpenLibm 0.8.7 `src/s_expm1f.c` | Sun; adapted reduction/reconstruction with a different quotient polynomial; `exp_series`, ordinary `exp` and `exp2` use local Taylor coefficients |
| `ops/shared/math_log.rs`: `reduce_log_arg`, `k_log1p_rem`, `log_from_mant`, `log_mant_hi_lo_ol`, `log2_from_mant`, `log10_from_mant`, `log_finite_positive`, `log_lanes`, `log2_lanes`, `log10_lanes`, `log1p_poly_rem`, `log1p_primary_y`, `log1p_general_y`, `log1p_lanes` | OpenLibm 0.8.7 `src/e_logf.c`, `e_log2f.c`, `e_log10f.c`, `k_logf.h`, `s_log1pf.c` | Sun; constants, coefficients and reconstruction; `log2_positive_pair` uses a local atanh series over the shared reduction |
| `ops/shared/complex_math.rs`: `exp_pair`, `exp_finite`, `exp` | FreeBSD 14.3.0 `lib/msun/src/s_cexp.c`, `k_exp.c` | BSD-2; David Schultz; scaled exponential and Annex G reductions |
| `ops/shared/complex_math.rs`: `log_pair`, `log_magnitude`, `log`, `two_sum` | FreeBSD 14.3.0 `lib/msun/src/s_clog.c`, `math_private.h::_2sum` | BSD-2, Bruce D. Evans, and Sun, respectively; cancellation-safe logarithmic magnitude and principal argument |
| `ops/shared/complex_math.rs`: `log1p`, `expm1`; `dtype/complex.rs`: `Complex::expm1_native` in `complex_canonical!` | PyTorch 2.14.0 `c10/util/complex_math.h`, `log1p` CPU path and `expm1` | BSD-3; `expm1` delegates to the native-width implementation |
| `ops/shared/complex_math.rs`: `log2` | PyTorch 2.14.0 `aten/src/ATen/cpu/vec/vec256/vec256_complex_double.h`, `Vectorized::log2` | BSD-3; componentwise division by real ln2, rather than c10's complex division; `exp2` and `log10` here are mathematical compositions |
| `dtype/complex.rs`: `Complex::quotient` in `complex_canonical!` | PyTorch 2.14.0 `torch/headeronly/util/complex.h`, `complex::operator/=` (included by `c10/util/complex.h`) | BSD-3; c10's NumPy-style scaled division |
| `dtype/complex_functions/sqrt.rs`: `sqrt_pair`, `sqrt_general` in `sqrt_items!` | FreeBSD 14.3.0 `lib/msun/src/s_csqrt.c`; Algorithm 312 (CACM 10, October 1967) | BSD-2; David Schultz; scaled principal root |
| `dtype/complex_functions/circular_hyperbolic.rs`: `sin_pair`, `cosh_pair`, `tan_pair`, `sinh_pair`, `tanh_pair` | FreeBSD 14.3.0 `lib/msun/src/s_csinh.c`, `s_ccosh.c`, `s_ctanh.c`, `s_ctanhf.c`; Kahan (1987), Branch Cuts for Complex Elementary Functions | BSD-2; Bruce D. Evans, Steven G. Kargl and David Schultz; rotations, scaled products and tangent formula |
| `dtype/complex_functions/support.rs`: `half_exp_products` | FreeBSD 14.3.0 `lib/msun/src/k_exp.c`, `k_expf.c` | BSD-2; David Schultz; significand and split power-of-two scaling |
| `dtype/complex_functions/inverse.rs`: `asinh_pair`, `asin_pair`, `acos_pair`, `acosh_pair`, `atanh_pair`, `atan_pair` | FreeBSD 14.3.0 `lib/msun/src/catrig.c` | BSD-2; Stephen Montgomery-Smith; special values, rotations and factored atanh; fixture-backed c10 acos/acosh conventions retained |
| `dtype/complex_functions/inverse.rs`: `hull` | T. E. Hull, T. F. Fairgrieve and P. T. P. Tang, 1997, “Implementing the Complex Arcsine and Arccosine Functions Using Exception Handling”, [ACM TOMS 23(3), 299–335](https://doi.org/10.1145/275323.275324) | Mathematical algorithm reference; no licence to copy ACM implementation code is asserted |
| `ops/pow/complex.rs`: `power` | Principal definition `exp(exponent * log(base))`; ISO C N1570 §7.3.8.2 | Mathematical composition; shared permissive exp/log implementations |
| `ops/pow/complex.rs`: `annex_product` | LLVM compiler-rt 7.1.0 `lib/builtins/muldc3.c` | MIT option; native-width four-product arithmetic and Annex G infinity recovery |
| `ops/div_floor/element.rs`: `floor_quotient` in `floor_element!` | PyTorch 2.14.0 `c10/util/generic_math.h`, `div_floor_floating` | BSD-3; quotient reconstructed from remainder, sign fix and rounding snap |
| `ops/shared/complex_apply.rs`: `log_add_exp`, `log_add_minmax` | PyTorch 2.14.0 `aten/src/ATen/native/cpu/LogAddExp.h`, complex `_log_add_exp_helper`, `_logcumsumexp_minmax` | BSD-3; NaN ordering and equal-infinity branches |

The inventory also classifies search hits in `dtype/complex.rs` (native operation trait
declarations, equality and `sgn`), `ops/shared/complex_compare.rs`,
`ops/add/scalar_kernel/complex.rs`, `ops/shared/complex_apply.rs` (quotient call sites),
`ops/div_floor/{mod.rs,half/mod.rs}`, `ops/remainder/mod.rs`, `ops/pow/{mod.rs,complex_tests.rs}`
and `ops/shared/math_screen_tests.rs` as semantic references, delegations or oracle uses.
Their implemented ports are attributed at the owning routine above. The `glibc` references in
`ops/shared/math_screen_tests.rs` identify host accuracy oracles, not copied numerical code.
The unbounded search also matches words such as “supported” and “reported”, hexadecimal
fixtures containing `c10`, and topology facts “derived from” other facts; those are not ports.

## Sun fdlibm notice

Retained by the scalar math files above through FreeBSD msun, OpenLibm and musl:

```text
Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.

Developed at SunPro, a Sun Microsystems, Inc. business.
Permission to use, copy, modify, and distribute this
software is freely granted, provided that this notice
is preserved.
```

Some FreeBSD files (`e_asin.c`, `e_acos.c`, `e_sinh.c`, `e_cosh.c`, `e_acosh.c`,
`e_atanh.c`) use the following development credit in the same permission notice:

```text
Developed at SunSoft, a Sun Microsystems, Inc. business.
```

The F32 conversions in OpenLibm and musl credit:

```text
Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com.
```

## FreeBSD msun notice

Reproduced from OpenLibm 0.8.7's licence file for FreeBSD project contributions.
The individual Sun-authored files in the inventory retain the Sun notice above.

```text
Copyright 1992-2011 The FreeBSD Project. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

1. Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.
THIS SOFTWARE IS PROVIDED BY THE FREEBSD PROJECT ``AS IS'' AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE FREEBSD PROJECT OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

The views and conclusions contained in the software and documentation
are those of the authors and should not be interpreted as representing
official policies, either expressed or implied, of the FreeBSD
Project.
```

## musl MIT notice

This is musl's overall licence. Its Sun-derived `expf.c` and `erff.c` additionally
retain the individual Sun notice; the MIT notice does not replace it.

```text
Copyright © 2005-2020 Rich Felker, et al.

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## PyTorch BSD-3 notice

The following is the PyTorch 2.14.0 licence, retained for the c10 and ATen adaptations:

```text
From PyTorch:

Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
Copyright (c) 2011-2013 NYU                      (Clement Farabet)
Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

From Caffe2:

Copyright (c) 2016-present, Facebook Inc. All rights reserved.

All contributions by Facebook:
Copyright (c) 2016 Facebook Inc.

All contributions by Google:
Copyright (c) 2015 Google Inc.
All rights reserved.

All contributions by Yangqing Jia:
Copyright (c) 2015 Yangqing Jia
All rights reserved.

All contributions by Kakao Brain:
Copyright 2019-2020 Kakao Brain

All contributions by Cruise LLC:
Copyright (c) 2022 Cruise LLC.
All rights reserved.

All contributions by Tri Dao:
Copyright (c) 2024 Tri Dao.
All rights reserved.

All contributions by Arm:
Copyright (c) 2021, 2023-2025 Arm Limited and/or its affiliates

All contributions from Caffe:
Copyright(c) 2013, 2014, 2015, the respective contributors
All rights reserved.

All other contributions:
Copyright(c) 2015, 2016 the respective contributors
All rights reserved.

Caffe2 uses a copyright model similar to Caffe: each contributor holds
copyright over their contributions to Caffe2. The project versioning records
all such contribution and copyright details. If a contributor wants to further
mark their specific copyright on a particular contribution, they should
indicate their copyright solely in the commit message of the change when it is
committed.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
   and IDIAP Research Institute nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

## FreeBSD complex-function notices

Retained verbatim from the individual files named above:

```text
/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2007 David Schultz <das@FreeBSD.ORG>
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 */
```

```text
/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2011 David Schultz <das@FreeBSD.ORG>
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 */
```

```text
/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2005 Bruce D. Evans and Steven G. Kargl
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice unmodified, this list of conditions, and the following
 *    disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR
 * IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
 * OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
 * IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT
 * NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
 * THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
```

```text
/*-
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Copyright (c) 2011 David Schultz
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice unmodified, this list of conditions, and the following
 *    disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR
 * IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
 * OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
 * IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT
 * NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
 * THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
```

```text
/*-
 * Copyright (c) 2012 Stephen Montgomery-Smith <stephen@FreeBSD.ORG>
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 */
```

```text
/*-
 * Copyright (c) 2013 Bruce D. Evans
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice unmodified, this list of conditions, and the following
 *    disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR
 * IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
 * OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
 * IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT
 * NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
 * THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
```

## LLVM compiler-rt MIT notice

```text
Copyright (c) 2009-2015 by the contributors listed in CREDITS.TXT

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```
