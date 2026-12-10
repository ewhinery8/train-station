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

//! Circular functions by rotation, hyperbolic products, and Kahan's complex tangent formula.

macro_rules! circular_hyperbolic_items {
    ($real:ident) => {
        /// `sin(z) = -i sinh(i z)`, using symmetry to preserve the input zero signs.
        // Provenance: FreeBSD 14.3.0 lib/msun/src/s_csinh.c (BSD-2-Clause).
        fn sin_pair(real: $real, imaginary: $real) -> ($real, $real) {
            if imaginary.is_infinite() && !real.is_finite() {
                // Annex G leaves this infinity's sign unspecified; keep the CPU fixture's +.
                return (NAN, INFINITY);
            }
            let (hyperbolic_real, hyperbolic_imaginary) = sinh_pair(imaginary, real);
            (hyperbolic_imaginary, hyperbolic_real)
        }

        /// Hyperbolic sine from its real hyperbolic and circular factors.
        // Provenance: FreeBSD 14.3.0 lib/msun/src/s_csinh.c (BSD-2-Clause).
        fn sinh_pair(real: $real, imaginary: $real) -> ($real, $real) {
            if imaginary == 0.0 {
                return (real.sinh(), imaginary);
            }
            if !imaginary.is_finite() {
                return (
                    if real == 0.0 {
                        real
                    } else if real.is_infinite() {
                        INFINITY
                    } else {
                        NAN
                    },
                    NAN,
                );
            }
            if real.is_nan() {
                return (NAN, NAN);
            }

            let (sine, cosine) = imaginary.sin_cos();
            if real.is_infinite() {
                return (real * cosine, INFINITY * sine);
            }
            if real.abs() <= ($real::MAX_EXP - 1) as $real * LN_2 {
                return (real.sinh() * cosine, real.cosh() * sine);
            }

            half_exp_products(real.abs(), cosine * (1.0 as $real).copysign(real), sine)
        }

        /// Hyperbolic cosine; the imaginary zero follows the product of input signs.
        // Provenance: FreeBSD 14.3.0 lib/msun/src/s_ccosh.c (BSD-2-Clause).
        fn cosh_pair(real: $real, imaginary: $real) -> ($real, $real) {
            if imaginary == 0.0 {
                let zero = if real.is_nan() {
                    imaginary
                } else {
                    (1.0 as $real).copysign(real) * imaginary
                };
                return (real.cosh(), zero);
            }
            if !imaginary.is_finite() {
                // Annex G permits either sign for these zeros. Preserve the recorded +0.
                return (
                    if real.is_infinite() { INFINITY } else { NAN },
                    if real == 0.0 { 0.0 } else { NAN },
                );
            }
            if real.is_nan() {
                return (NAN, NAN);
            }

            let (sine, cosine) = imaginary.sin_cos();
            if real.is_infinite() {
                return (INFINITY * cosine, real * sine);
            }
            if real.abs() <= ($real::MAX_EXP - 1) as $real * LN_2 {
                return (real.cosh() * cosine, real.sinh() * sine);
            }

            half_exp_products(real.abs(), cosine, sine * (1.0 as $real).copysign(real))
        }

        /// Tangent is the component rotation of hyperbolic tangent.
        // Provenance: FreeBSD 14.3.0 lib/msun/src/s_ctanh.c (BSD-2-Clause).
        fn tan_pair(real: $real, imaginary: $real) -> ($real, $real) {
            let (hyperbolic_real, hyperbolic_imaginary) = tanh_pair(imaginary, real);
            (hyperbolic_imaginary, hyperbolic_real)
        }

        /// Kahan's formula multiplied through by `cos(imaginary)^2`, avoiding tan overflow
        /// and retaining accuracy near a pole. Large real parts use the decaying exponential.
        // Provenance: Kahan (1987), Branch Cuts for Complex Elementary Functions;
        // FreeBSD 14.3.0 lib/msun/src/s_ctanh.c and s_ctanhf.c (BSD-2-Clause).
        fn tanh_pair(real: $real, imaginary: $real) -> ($real, $real) {
            if real.is_infinite() {
                let direction = if imaginary.is_finite() {
                    let (sine, cosine) = imaginary.sin_cos();
                    sine * cosine
                } else {
                    imaginary
                };
                return (
                    (1.0 as $real).copysign(real),
                    (0.0 as $real).copysign(direction),
                );
            }
            if real.is_nan() {
                return (NAN, if imaginary == 0.0 { imaginary } else { NAN });
            }
            if !imaginary.is_finite() {
                return (if real == 0.0 { real } else { NAN }, NAN);
            }

            let (sine, cosine) = imaginary.sin_cos();
            let saturation = if $real::MANTISSA_DIGITS == 24 {
                11.0
            } else {
                22.0
            };
            if real.abs() >= saturation {
                let decay = (-real.abs()).exp();
                return (
                    (1.0 as $real).copysign(real),
                    ((4.0 * sine * cosine) * decay) * decay,
                );
            }

            let hyperbolic_sine = real.sinh();
            let denominator = cosine * cosine + hyperbolic_sine * hyperbolic_sine;

            (
                hyperbolic_sine * real.cosh() / denominator,
                sine * cosine / denominator,
            )
        }
    };
}

pub(super) use circular_hyperbolic_items;
